#pragma once
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/layers/aux_hidden_states.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include "qvac_grid/models/glm5_next/glm5_next_runtime_config.h"
#include "qvac_grid/models/glm5_next/glm5_next_forward_metadata.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/multimodal/multimodal_embedding.h"
#include "qvac_grid/mem_cache/hicache_device_pools.h"
#include <functional>
#include <map>

namespace qvac_grid {
class DSATokenToKVPool;
class Glm5NextDecoderLayer;
class AutotuneTable;
class TpModelWorker;
// Ownership for the hybrid pool: shared request rows, DSA latent/index/tail
// storage, and KDA token-major convolution + FP32 recurrence state. The
// ModelRunner's model owns this bundle; SchedulerLoop owns allocation/cache
// policy.
struct Glm5NextPools {
  std::shared_ptr<RequestToTokenPool> requests;
  std::shared_ptr<DSATokenToKVPool> dsa;
  std::shared_ptr<MambaStatePool> kda;
  bool mamba_extra_buffer = true;
};
// The GLM target's model boundary. The DSA attention and decoder layer
// classes supply typed attention and decoder objects; embedding, final
// norm/logits and checkpoint residency are bound by the loader. Every
// binding is required, including vision residency.
struct Glm5NextModelBindings {
  std::function<void()> load_weights;
  RotaryCacheReservation rotary_cache_reservation;
  std::function<std::int64_t(std::int64_t, std::int64_t, std::int64_t)> omitted_resident_bytes;
  std::function<void(Glm5NextPools)> bind_pools;
  std::function<at::Tensor(ForwardBatch&)> embed;
  // Final norm and head; FULL capture returns the auxiliary states.
  std::function<LogitsProcessorOutput(const at::Tensor&, ForwardBatch&, const AuxHiddenStates&)> logits;
  std::function<void(ForwardBatch&, const std::vector<std::int64_t>&)> prepare_attention;
  std::function<void(ForwardBatch&, const Glm5NextForwardMetadata&)> prepare_graph_attention;
  std::function<at::Tensor()> topk_indices;
  // NEXTN shares the target's embedding and head, without target mHC/final norm.
  std::function<at::Tensor(const at::Tensor&)> embed_tokens;
  // Selects and loads the vision attention backend for --mm-attention-backend
  // (shared vision selector); the worker calls it before graph capture.
  std::function<void(std::string_view)> prepare_vision;
  std::function<std::vector<at::Tensor>(std::span<const MultimodalDataItem* const>)> encode_images;
  std::function<at::Tensor(const at::Tensor&)> head_logits;
  std::function<at::Tensor(const at::Tensor&, const ForwardBatch&)> dp_draft_head_logits;
  // The loaded input embedding and lm_head an external draft borrows (DFLASH
  // mask embedding and selector head).
  std::function<const VocabParallelEmbedding&()> input_embeddings;
  std::function<const ParallelLMHead&()> lm_head;
  std::vector<std::shared_ptr<Glm5NextDecoderLayer>> layers;
};
struct Glm5NextTargetOutput {
  LogitsProcessorOutput logits;
  at::Tensor topk_indices;
};
class Glm5NextExecutableModel final : public ExecutableModel, public PrefillCudaGraphModel {
 public:
  Glm5NextExecutableModel(Glm5NextConfig, Glm5NextModelBindings);
  ~Glm5NextExecutableModel() override;
  std::string_view architecture() const noexcept override { return "Glm5NextForConditionalGeneration"; }
  std::int64_t vocab_size() const noexcept override { return vocab_size_; }
  void load_weights() override;
  RotaryCacheReservation rotary_cache_reservation() const override {
    return bindings_.rotary_cache_reservation;
  }
  // The profiled Glm5NextPools, bound before the runner's alloc_memory_pool.
  void bind_pools(Glm5NextPools pools);
  // NEXTN's one-layer draft MLA/index pools, packed into this target's HiCache
  // stack.
  void set_mtp_draft_device_pools(std::vector<std::shared_ptr<DSATokenToKVPool>> pools);
  HiCacheDevicePools get_hicache_device_pools(std::shared_ptr<const PackageKernels>) const;
  void alloc_memory_pool() override;
  [[nodiscard]] const Glm5NextModelBindings& bindings() const noexcept { return bindings_; }
  void prepare_multimodal_inputs(ForwardBatch&) override;
  void clear_multimodal_cache() override { mm_embedding_.clear(); }
  ModelRunnerOutput forward(ForwardBatch&, std::int64_t = 1) override;
  void prepare_sequence(std::int64_t, std::int64_t, std::int64_t) override;
  void begin_external_sequence(std::int64_t, std::int64_t) override;
  void assign_kv_locations(std::int64_t, std::int64_t, std::span<const std::int32_t>) override;
  void end_sequence(std::int64_t) override;
  void copy_recurrent_slot(std::int64_t, std::int64_t) override;
  void clear_recurrent_slot(std::int64_t) override;
  void reset_state() override;
  void release_cuda_graphs() override;
  void set_dflash_layers_to_capture(std::span<const std::int64_t>) override;
  // The external draft's KV geometry, charged per target row before the pools
  // are sized.
  void set_speculative_draft_layout(const ModelMemoryLayout&) override;
  [[nodiscard]] const std::optional<ModelMemoryLayout>& external_draft_layout() const noexcept {
    return external_draft_layout_;
  }
  const VocabParallelEmbedding& get_input_embeddings() const override;
  const ParallelLMHead& lm_head() const override;
  // Breakable prefill replays since capture (graph observability).
  [[nodiscard]] std::uint64_t prefill_graph_replays() const noexcept;
  // ModelRunner::init_cuda_graphs inputs over the installed backend.
  [[nodiscard]] CudaGraphInit::Decode decode_graph_init(ModelRunner&, const std::vector<std::int64_t>&);
  [[nodiscard]] CudaGraphInit::Prefill prefill_graph_init(ModelRunner&, const std::vector<std::int64_t>&,
                                                          std::int64_t, bool enable_hicache = false);
  // EAGLE's target side. Acceptance/commit remain in the shared worker;
  // these forwards write KV and positional KDA scratch, never working state.
  void reserve_verify(std::int64_t width);
  [[nodiscard]] std::int64_t verify_width() const noexcept { return verify_width_; }
  Glm5NextTargetOutput forward_target_verify(ForwardBatch&);
  Glm5NextTargetOutput forward_target_verify_graph(ForwardBatch&, const Glm5NextForwardMetadata&);
  // An external uniform verify block (DFLASH) on the runner's decode graph
  // runner (num_tokens_per_bs = block size). The adapter stages GLM's
  // host-planned DSA rows and KDA working slots, as the decode graph does; FULL
  // capture returns the DFLASH auxiliary states.
  [[nodiscard]] CudaGraphInit::Decode uniform_verify_graph_init(ModelRunner&,
      std::vector<std::int64_t> buckets, std::int64_t width, std::int64_t requests);
  LogitsProcessorOutput forward_uniform_verify_graph(ForwardBatch&, const Glm5NextForwardMetadata&);
  // MambaAttnBackendBase forward metadata: the working slots the shared
  // update_mamba_state_after_mtp_verify commits into after acceptance.
  void publish_verify_state_slots(const at::Tensor& slots, const at::Tensor& track_indices);
  void capture_prefill_shape(std::int64_t, std::int64_t) override;
  void finish_prefill_capture() override;
  at::Tensor forward_decode_graph(ForwardBatch&, const Glm5NextForwardMetadata&);
  std::int64_t graph_recurrent_slot(std::int64_t row) const;
  std::int64_t recurrent_state_capacity() const;
 private:
  at::Tensor forward_prefill_graph(ForwardBatch&, bool capture_scratch = false,
                                   AuxHiddenStateList* aux = nullptr);
  // Decoder stack; with DFLASH capture, records each marked layer's input
  // residual contracted over the mHC copies.
  at::Tensor forward_layers(at::Tensor hidden, ForwardBatch&, AuxHiddenStateList* aux);
  void publish_verify_state_slots(const ForwardBatch&);
  std::int64_t vocab_size_;
  std::int64_t hc_mult_ = 1;
  std::vector<bool> layers_to_capture_;
  bool dflash_capture_ = false;
  std::optional<ModelMemoryLayout> external_draft_layout_;
  std::vector<int> full_layer_ids_, recurrent_layer_ids_;
  Glm5NextPools pools_;
  std::vector<std::shared_ptr<DSATokenToKVPool>> mtp_draft_device_pools_;
  Glm5NextModelBindings bindings_;
  std::vector<std::optional<RequestSlotAllocation>> rows_;
  std::vector<std::int64_t> recurrent_slots_;
  bool loaded_ = false;
  bool mrope_ = false;
  // Pin: SGLANG_VLM_CACHE_SIZE_MB=100, separate from preprocessing cache.
  MultimodalEmbedding mm_embedding_{100 * 1024 * 1024};
  std::unique_ptr<class BreakableCudaGraph> prefill_graph_;
  std::unique_ptr<ForwardBatch> prefill_batch_;
  ModelRunner* prefill_runner_ = nullptr;
  bool prefill_capture_scratch_ = false;
  std::int64_t verify_width_ = 0;
};
// Typed DSA/KDA input adapters; ModelRunner owns the shared verify runner.
void capture_glm5_next_verify(ModelRunner&, const std::vector<std::int64_t>&,
    std::int64_t width, std::int64_t requests);
Glm5NextTargetOutput replay_glm5_next_verify(ModelRunner&, ForwardBatch&);
// Build the DSA/KDA hybrid through the shared attention backend registry.
// No scheduler/runner code knows the model name. The returned hybrid
// delegates index metadata to DSA.
std::unique_ptr<AttentionBackend> make_glm5_next_attention_backend(
    const Glm5NextConfig&, const Glm5NextPools&, const PackageKernels&,
    const AutotuneTable&, std::shared_ptr<class FlashAttentionOps>,
    std::shared_ptr<class TopkV2Ops>, bool use_gdc, std::int64_t tp_size,
    LinearAttnBackends = {"triton", "triton", "triton"}, DsaAttentionOptions = {});
// Token, request and recurrent capacities come profiled from the caller.
Glm5NextPools make_glm5_next_pools(const Glm5NextConfig&,
    const Glm5NextRuntimeConfig&, const at::Device&, std::int64_t token_capacity,
    std::int64_t request_capacity, std::int64_t recurrent_capacity,
    std::int64_t tail_extra_slots);
ModelFactory make_glm5_next_model_factory(Glm5NextConfig, Glm5NextModelBindings);
class Glm5NextTpModelWorker;
std::unique_ptr<Glm5NextTpModelWorker> make_glm5_next_tp_worker(
    ModelRunnerConfig, const Glm5NextConfig&, const Glm5NextRuntimeConfig&,
    Glm5NextPools, Glm5NextModelBindings, std::unique_ptr<AttentionBackend>);
// Load the complete checkpoint, MIN-profile across TP ranks, then allocate
// the pools and construct the ordinary TpModelWorker. Graphs are installed
// later.
std::unique_ptr<TpModelWorker> make_glm5_next_profiled_worker(
    const ModelRuntimeContext&, std::shared_ptr<AotKernelPackage>);
}  // namespace qvac_grid
