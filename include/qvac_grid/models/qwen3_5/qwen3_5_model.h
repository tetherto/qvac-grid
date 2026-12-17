#pragma once

#include "qvac_grid/models/qwen3_vl/qwen3_vl_vision.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_decoder_layer.h"

#include "qvac_grid/model_executor/executable_model.h"
#include "qvac_grid/layers/attention/gated_delta_net.h"
#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/layers/norm/gemma_rms_norm.h"
#include "qvac_grid/layers/linear/dense_gated_mlp.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"
#include "qvac_grid/distributed/parallel_config.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/multimem_all_gather.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"

#include <ATen/ATen.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

struct MultimodalDataItem;

// One forward of the text model over a packed batch.
struct Qwen3_5Batch {
  bool decode = false;
  bool piecewise_graph = false;
  at::Tensor input_ids;          // int64 [T]
  at::Tensor input_embeds;       // optional full, already TP-reduced [T,H]
  FullAttentionBatch attention;  // positions, KV slots, FlashInfer plan
  GatedDeltaBatch linear_attention;
  // Row of each sequence's last token (LogitsProcessor prunes to these).
  at::Tensor last_token_rows;    // int64 [N]
  // Breakable prefill CUDA graph bucket: the dense segments run on this many
  // token rows (pad ids 0; positions must be 0 past the real tokens), the
  // attention / GatedDeltaNet cores on the real ones. 0 = no padding.
  std::int64_t padded_tokens = 0;
  // Prepared before forward/capture; tensor storage remains stable across replay.
  std::shared_ptr<std::vector<Qwen3_5Batch>> rank_batches;

};

// Qwen3_5ForConditionalGeneration / Qwen3_5ForCausalLM text model:
// embedding, decoder layers (GatedDeltaNet or gated full attention, each
// followed by the dense MLP, with GemmaRMSNorm input/post-attention norms
// and the fused residual adds of LayerCommunicator), final norm and
// lm_head. Every dimension comes from the checkpoint config; every kernel
// from the verified package.
class Qwen3_5Model final {
 public:
  // Qwen3_5ForCausalLM.packed_modules_mapping.
  [[nodiscard]] static const PackedModulesMapping& packed_modules_mapping();

  Qwen3_5Model(const std::filesystem::path& model_directory,
               const PackageKernels& kernels, const AutotuneTable& tuning,
               const at::Device& device, std::int64_t tp_rank = 0,
               std::int64_t tp_size = 1,
               LinearAttnBackends linear_backends = {"triton", "triton", "triton"},
               std::string_view kv_cache_dtype = "auto");
  // Every rank of `parallel`: the shards of a process driving all its local
  // devices, or, given the worker's process-rank TP group, this process's
  // rank (one rank per process).
  Qwen3_5Model(const std::filesystem::path& model_directory,
              std::shared_ptr<const AotKernelPackage> package,
              const AutotuneTable& tuning, const ParallelConfig& parallel,
              std::shared_ptr<NcclGroup> process_group = nullptr,
              LinearAttnBackends linear_backends = {"triton", "triton", "triton"},
              std::string_view kv_cache_dtype = "auto");

  [[nodiscard]] const Qwen3_5TextConfig& config() const noexcept { return config_; }
  [[nodiscard]] const Qwen3_5TextConfig& local_config() const noexcept { return local_config_; }
  [[nodiscard]] bool fp8_kv_cache() const noexcept { return fp8_kv_cache_; }
  [[nodiscard]] std::int64_t num_full_attention_layers() const noexcept {
    return static_cast<std::int64_t>(full_attention_.size());
  }
  [[nodiscard]] std::int64_t num_linear_attention_layers() const noexcept {
    return static_cast<std::int64_t>(linear_attention_.size());
  }

  // One shared page-size-1 MHA pool per local TP rank. The first physical
  // token remains the padding row.
  [[nodiscard]] std::vector<std::shared_ptr<PagedAttentionKvPool>>
  allocate_kv_pools(std::int64_t token_slots, std::int64_t state_slots,
                    std::int64_t max_context_length) const;
  // Register this model's layer descriptors on runner-owned pools after the
  // model weights have loaded and memory sizing has resolved their capacity.
  void bind_memory_pools(
      std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools,
      std::span<const std::shared_ptr<MambaStatePool>> state_pools) const;
  // Physical pool geometry plus the per-layer descriptors consumed by the
  // shared KVCacheConfigurator.
  [[nodiscard]] ModelMemoryLayout memory_layout() const;
  [[nodiscard]] std::vector<RotaryEmbedding*> rotary_embeddings() const;
  [[nodiscard]] std::vector<std::shared_ptr<MambaStatePool>>
  allocate_state_pools(std::int64_t slots) const;

  // All-reduce setup for the TP group: FlashInfer all-reduce fusion when its
  // workspace preflight passes, CustomAllReduceV2 when the topology admits
  // it, NCCL for every other reduction. Topologies that would need the
  // legacy custom all-reduce, which this runtime does not implement, are
  // refused. A process-rank worker decides with every rank (the FlashInfer
  // workspace through the worker's rendezvous, the custom all-reduce over
  // the group).
  void configure_collectives(const AotKernelPackage& package,
                             bool enforce_disable_flashinfer_allreduce_fusion,
                             std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous = nullptr);
  // Hold across every CUDA-graph capture of the model.
  [[nodiscard]] CustomAllReduceV2::Capture collective_graph_capture() const;
  void capture_barrier() const { if (tp_group_) tp_group_->barrier(); }
  std::uint64_t piecewise_replays() const;
  void release_prefill_graphs();
  bool optimized_allreduce_enabled() const {
    return tp_group_ &&
           (tp_group_->flashinfer_allreduce_enabled() || tp_group_->custom_all_reduce_enabled());
  }
  const char* configured_collective_backend() const {
    if (!tp_group_) return "none";
    const bool flashinfer = tp_group_->flashinfer_allreduce_enabled();
    const bool custom = tp_group_->custom_all_reduce_enabled();
    return flashinfer && custom ? "flashinfer_trtllm+custom_all_reduce_v2"
           : flashinfer         ? "flashinfer_trtllm"
           : custom             ? "custom_all_reduce_v2"
                                : "nccl";
  }
  std::uint64_t optimized_allreduce_calls() const {
    return tp_group_ ? tp_group_->flashinfer_allreduce_calls() + tp_group_->custom_all_reduce_calls()
                     : 0;
  }

  // Copy rank inputs and plan attention outside captured forwards. Reusing a
  // prepared batch updates storage in place and rejects shape changes.
  void prepare_batch(Qwen3_5Batch& batch) const;

  // DFLASH target hook: layer outputs are captured at the following layer's
  // residual/input-norm boundary. Install before graph initialization.
  void set_dflash_layers_to_capture(std::span<const std::int64_t> layer_ids);
  bool capture_aux_hidden_states() const { return capture_aux_hidden_states_; }

  // Final-norm hidden states [T, H] (bf16).
  [[nodiscard]] at::Tensor forward_hidden(
      const Qwen3_5Batch& batch,
      std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools,
      std::span<const std::shared_ptr<MambaStatePool>> pools,
      AuxHiddenStateList* aux = nullptr) const;
  // fp32 logits [N, vocab] of each sequence's last token.
  [[nodiscard]] at::Tensor forward(
      const Qwen3_5Batch& batch,
      std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools,
      std::span<const std::shared_ptr<MambaStatePool>> pools) const;
  // `draft`: the MTP draft model's LogitsProcessor (the shared lm_head with
  // the draft's own logits gatherer). `logits_buffer`: GraphSharedOutput rows
  // the FP32 logits are written into when the shapes match.
  [[nodiscard]] at::Tensor compute_logits(const at::Tensor& hidden,
                                          const at::Tensor& last_token_rows,
                                          bool draft = false,
                                          const at::Tensor& logits_buffer = {}) const;

  [[nodiscard]] LogitsProcessorOutput process_logits(const at::Tensor& hidden,
      const LogitsMetadata& metadata, bool draft = false,
      const AuxHiddenStates& aux = at::Tensor{}) const;
  // The logits gatherers of the target and of the MTP draft
  // (make_logits_gatherer; null gathers with the TP group's NCCL all-gather).
  void set_logits_gatherers(std::shared_ptr<MultimemAllGatherer> target,
                            std::shared_ptr<MultimemAllGatherer> draft) {
    logits_gatherer_ = std::move(target);
    draft_logits_gatherer_ = std::move(draft);
  }

  // Shared with the MTP draft (set_embed_and_head / the target lm_head).
  // VocabParallelEmbedding's weight (this rank's padded vocabulary shard).
  [[nodiscard]] const at::Tensor& embedding() const { return embed_tokens_->param("weight").data; }
  [[nodiscard]] const VocabParallelEmbedding& get_input_embeddings() const { return *embed_tokens_; }
  [[nodiscard]] const ParallelLMHead& lm_head() const { return *lm_head_; }
  [[nodiscard]] at::Tensor embed_input_ids(const at::Tensor& ids) const;
  [[nodiscard]] std::shared_ptr<const RotaryEmbedding> rope() const noexcept { return rope_; }
  [[nodiscard]] Qwen3VLMoeVisionModel* visual() const noexcept { return visual_.get(); }
  // A multimodal process-rank model captures one prefill-graph body that reads
  // input embeddings; text-only batches embed
  // their IDs outside the graph and replay it.
  [[nodiscard]] bool prefill_graph_reads_embeds() const noexcept {
    return visual_ && ranks_.empty();
  }
  at::Tensor embed_tokens(const at::Tensor&) const;
  std::vector<at::Tensor> encode_images(std::span<const MultimodalDataItem* const>) const;

 private:
  void load_weights(TorchCheckpoint& weights);
  ModelWeights weight_parameters_;
  Qwen3_5Model(const std::filesystem::path& model_directory,
              std::unique_ptr<PackageKernels> kernels, const AutotuneTable& tuning,
              const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size,
              LinearAttnBackends linear_backends, std::string_view kv_cache_dtype);
  [[nodiscard]] at::Tensor forward_parallel(
      const Qwen3_5Batch& batch,
      std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools,
      std::span<const std::shared_ptr<MambaStatePool>> pools,
      AuxHiddenStateList* aux) const;

  Qwen3_5TextConfig config_;
  Qwen3_5TextConfig local_config_;
  // The checkpoint's quantization config (nullptr: unquantized).
  std::unique_ptr<QuantizationConfig> quantization_;
  const PackageKernels& kernels_;
  at::Device device_;
  bool fp8_kv_cache_ = false;
  bool capture_aux_hidden_states_ = false;
  std::shared_ptr<RotaryEmbedding> rope_;
  std::unique_ptr<VocabParallelEmbedding> embed_tokens_;
  std::shared_ptr<PiecewiseGraphPool> piecewise_pool_;
  std::vector<std::unique_ptr<Qwen3_5DecoderLayer>> layers_;
  // Non-owning kind-indexed views into the decoder layers.
  std::vector<GatedFullAttention*> full_attention_;
  std::vector<GatedDeltaNet*> linear_attention_;
  std::unique_ptr<GemmaRmsNorm> final_norm_;
  std::unique_ptr<ParallelLMHead> lm_head_;
  std::unique_ptr<Qwen3VLMoeVisionModel> visual_;
  // The coordinating execution mode: one model shard and stream per local
  // device, NCCL collectives at the layer boundaries. A process-rank
  // worker has no local peers; its group spans the processes.
  std::vector<std::unique_ptr<PackageKernels>> rank_kernels_;
  std::vector<std::unique_ptr<Qwen3_5Model>> ranks_;
  std::shared_ptr<NcclGroup> tp_group_;
  std::shared_ptr<MultimemAllGatherer> logits_gatherer_;
  std::shared_ptr<MultimemAllGatherer> draft_logits_gatherer_;
  mutable std::map<const FlashInferPagedAttention*, std::unique_ptr<FlashInferPagedAttention>>
      rank_attention_;
  mutable std::map<const TritonPagedAttention*, std::unique_ptr<TritonPagedAttention>> rank_triton_attention_;
  // Eager break closures reference these stable objects, refreshed per forward.
  mutable Qwen3_5Batch prefill_batch_;
  // Destroy graphs before model weights, metadata, eager buffers and pools.
  mutable std::unique_ptr<BreakableCudaGraph> prefill_graph_;
};

}  // namespace qvac_grid
