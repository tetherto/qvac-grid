#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "qvac_grid/model_executor/executable_model.h"
#include "qvac_grid/mem_cache/mamba_radix_cache_strategy.h"
#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/models/qwen4_exp/qwen_decode_cuda_graph.h"
#include "qvac_grid/models/qwen4_exp/qwen_decoder_layer.h"
#include "qvac_grid/models/qwen4_exp/qwen_dp_rows.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen_text_model.h"
#include "qvac_grid/speculative/speculative_model.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/multimodal/multimodal_embedding.h"

namespace qvac_grid {

struct FlashinferAllreduceRendezvous;
class MultimemAllGatherer;
class SpeculativeAotOps;
class SpeculativeDraftModel;
class QwenEagleDraftWorker;
class Qwen3VLMoeVisionModel;

// Qwen4Exp on a ModelRunner: the text model, the MTP draft and the Qwen decode
// CUDA graphs, over the runner's pools. The shared EagleWorker owns greedy
// speculative orchestration; this adapter keeps model graph execution,
// position encoding and n-gram (PLE) state behind the model boundary.
struct QwenModelRuntimeOptions {
  std::int64_t max_prefill_tokens = 16384;
  std::string decode_graph_batch_sizes;
  // The resolved --mamba-radix-cache-strategy and !--disable-overlap-schedule.
  MambaCacheStrategy mamba_strategy = MambaCacheStrategy::ExtraBuffer;
  bool overlap_schedule = true;
  // One-node attention DP (--attn-dp-size > 1): this rank's topology; unset at
  // attention DP 1.
  std::optional<DpAttentionConfig> dp_attention;
  // --enable-dp-lm-head: the LM head partitions over attention TP.
  bool enable_dp_lm_head = false;
  // --mm-attention-backend for the vision tower (empty: the device default).
  std::string mm_attention_backend;
  // --language-model-only: no vision tower, sized as a text checkpoint.
  bool language_model_only = false;
};

class QwenExecutableModel final : public ExecutableModel, private EagleWorkerBackend {
public:
  // The pools Qwen4Exp needs: MHA/QSA KV of head dimension 256 in 64-token
  // pages, gated delta net and PLE state per recurrent slot, and the
  // TARGET_VERIFY steps when MTP is on.
  [[nodiscard]] static ModelMemoryLayout
  memory_layout(const QwenModelConfig &config, std::int64_t tp_size,
                std::int64_t layer_limit, std::int64_t verify_width = 1);

  QwenExecutableModel(ModelRunner &runner,
                      std::filesystem::path model_directory,
                      TorchCheckpoint checkpoint,
                      const QwenModelConfig &config,
                      QwenKernelArtifacts artifacts,
                      std::int64_t max_sequence_length, std::int64_t layer_limit,
                      std::int64_t max_total_tokens,
                      std::size_t max_running_requests,
                      std::int64_t max_mamba_cache_size,
                      double mem_fraction_static,
                      double mamba_full_memory_ratio,
                      bool radix_cache, LinearAttnBackendOptions linear_attention = {},
                      QwenModelRuntimeOptions runtime_options = {},
                      std::uint32_t speculative_num_draft_tokens = 0);
  ~QwenExecutableModel() override;

  [[nodiscard]] std::string_view architecture() const noexcept override {
    return "Qwen4ExpForConditionalGeneration";
  }
  void load_weights() override;
  [[nodiscard]] RotaryCacheReservation rotary_cache_reservation() const override;
  void alloc_memory_pool() override;
  [[nodiscard]] std::unique_ptr<AttentionBackend> make_attention_backend() override;
  [[nodiscard]] CudaGraphInit cuda_graph_init() override;
  void after_cuda_graphs() override;
  // The worker's graph flags, before ModelRunner::init_cuda_graphs: the
  // prefill capture token ceiling (0: none) and ordinary decode graphs.
  void configure_cuda_graphs(std::int64_t prefill_capture_tokens, bool decode);
  // The draft's init_cuda_graphs: its prefill graphs, then the speculative
  // verify/draft/extend graphs, after the target's graphs.
  void init_draft_cuda_graphs();
  [[nodiscard]] ModelRunnerOutput
  forward(ForwardBatch &batch, std::int64_t split_forward_count = 1) override;
  [[nodiscard]] std::int64_t vocab_size() const noexcept override {
    return config_.vocab_size;
  }
  // Image and video inputs (a checkpoint with a vision_config): the resident
  // vision tower encodes each item, the shared merge places its rows in the
  // prefill embeddings, and the request's M-RoPE delta follows its slot.
  void prepare_multimodal_inputs(ForwardBatch &batch) override;
  void clear_multimodal_cache() override { mm_embedding_.clear(); }
  [[nodiscard]] bool has_vision_tower() const noexcept { return visual_ != nullptr; }
  // [4, T] layer positions of rows owned by the requests in `slots`, from
  // `positions` ([T] sequence positions, or [3|4, T] whose sequence row is
  // read): each request's M-RoPE delta is added on the M-RoPE axes. Rows are
  // request-major (consecutive rows per request) or step-major (one row per
  // request per step). Text-only serving adds nothing.
  [[nodiscard]] at::Tensor slot_positions(const at::Tensor &positions,
                                          const at::Tensor &slots,
                                          bool step_major = false) const;
  // Whether an active request carries a nonzero M-RoPE delta.
  [[nodiscard]] bool mrope_deltas_active() const noexcept { return mrope_delta_slots_ > 0; }

  // DFLASH target hooks (an external block draft verifies on this target;
  // no MTP draft is built). Layer ids are zero-based completed layers.
  void set_dflash_layers_to_capture(std::span<const std::int64_t> ids) override;
  void set_speculative_draft_layout(const ModelMemoryLayout &layout) override;
  const VocabParallelEmbedding &get_input_embeddings() const override;
  const ParallelLMHead &lm_head() const override;
  void speculative_tokens_committed(std::int64_t state_slot, std::int64_t length,
                                    std::span<const std::int64_t> consumed) override;
  // DFLASH TARGET_VERIFY graphs on the shared decode runner (the worker's
  // buckets and block width), staged by Qwen's verify graph adapter.
  [[nodiscard]] CudaGraphInit::Decode
  uniform_verify_graph_init(std::vector<std::int64_t> batch_sizes, std::int64_t width);
  // Before each uniform verify (eager or replay, outside the graph): the PLE
  // per-step n-gram contexts the shared verify commit scatters.
  void stage_uniform_verify_ple(const at::Tensor &recurrent_state_indices,
                                const at::Tensor &token_ids);
  // A replayed verify skips the backend's eager metadata: publish the
  // working (and checkpoint) slots the shared verify commit writes.
  void publish_uniform_verify_state_slots(const at::Tensor &recurrent_state_indices,
                                          const at::Tensor &track_indices);
  // The NEXTN verify body with the DFLASH captures (aux_hidden_states).
  [[nodiscard]] QwenTextModelOutput uniform_verify_output(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
      const at::Tensor &recurrent_state_indices, ForwardBatch &attention_batch);

  void begin_sequence(std::int64_t state_slot) override;
  void prepare_sequence(std::int64_t state_slot, std::int64_t prefix_length,
                        std::int64_t recurrent_slot) override;
  void begin_external_sequence(std::int64_t state_slot,
                               std::int64_t prefix_length) override;
  void assign_kv_locations(std::int64_t state_slot, std::int64_t start,
                           std::span<const std::int32_t> locations) override;
  void end_sequence(std::int64_t state_slot) override;
  void recurrent_slot_changed(std::int64_t slot) override;
  void reset_state() override;
  void release_cuda_graphs() override;

  [[nodiscard]] ModelRunner &runner() noexcept { return runner_; }
  [[nodiscard]] const QwenModelConfig &config() const noexcept {
    return config_;
  }
  [[nodiscard]] MambaCacheStrategy mamba_strategy() const noexcept {
    return runtime_options_.mamba_strategy;
  }
  [[nodiscard]] std::size_t max_running_requests() const noexcept {
    return max_running_requests_;
  }
  [[nodiscard]] double mem_fraction_static() const noexcept {
    return mem_fraction_static_;
  }
  [[nodiscard]] std::int64_t layer_count() const {
    return model_->layer_count();
  }
  [[nodiscard]] QwenTextModelDecode &text_model() { return *model_; }
  [[nodiscard]] const QwenTextModelDecode &text_model() const {
    return *model_;
  }
  [[nodiscard]] SpeculativeDraftModel *draft() const noexcept {
    return draft_;
  }
  void set_draft_worker_sink(std::function<void(std::unique_ptr<EagleDraftWorker>)> sink);
  ModelRunner& draft_runner() const;
  [[nodiscard]] SpeculativeAotOps *speculative_ops() const noexcept {
    return speculative_ops_.get();
  }
  [[nodiscard]] QwenDecodeCudaGraphRunner *graphs() const noexcept {
    return graphs_.get();
  }
  // The worker's attention-DP groups and kernels; null at attention DP 1.
  [[nodiscard]] const QwenDpAttention *dp_attention() const noexcept {
    return dp_ ? &*dp_ : nullptr;
  }

  // Decode CUDA graphs.
  [[nodiscard]] QwenDecodeGraphState decode_cuda_graph_state() const;
  [[nodiscard]] std::size_t
  decode_cuda_graph_node_count(const QwenDecodeGraphKey &key) const;
  // The LM-head logits gatherer (QwenModelBoundary::set_logits_gatherer);
  // the MTP draft shares the target's LM head and with it this gatherer.
  void set_logits_gatherer(std::shared_ptr<MultimemAllGatherer> gatherer);
  void invalidate_decode_cuda_graphs();

  // Speculative decoding with the MTP draft.
  [[nodiscard]] bool speculative_enabled() const noexcept;
  [[nodiscard]] SpeculativeAlgorithm speculative_algorithm() const noexcept;
  [[nodiscard]] SpeculativeDraftCapabilities
  speculative_capabilities() const noexcept;
  // End the request's MTP session (its draft KV and verification state).
  // The target sequence is kept.
  void extend_speculative_batch(
      std::span<const SpeculativePrefillRequest> requests);
  void end_speculative_sequence(std::int64_t state_slot);
  // EAGLE draft extend of a prefill chunk: the draft over the chunk's tokens
  // shifted by one, the last followed by tail_token (the next prompt token of a
  // middle chunk, else the sampled one), writing its KV at the slots the target
  // placed. seed: the chunk ends the prompt and seeds the request's first
  // speculative step. `start` is the chunk's first position.
  void extend_speculative_sequence(std::int64_t state_slot, std::int64_t start,
                                   const at::Tensor &token_ids,
                                   const at::Tensor &positions,
                                   const at::Tensor &target_hidden_states,
                                   const at::Tensor &tail_token, bool seed);
  [[nodiscard]] std::vector<SpeculativeModelOutput>
  speculative_decode_greedy_batch(
      std::span<const SpeculativeDecodeRequest> requests,
      std::size_t num_draft_tokens,
      std::span<const std::int64_t> track_slots = {},
      std::int64_t track_interval = 0);
  // Overlap scheduling with the EAGLE v2 worker: launch_speculative_step runs a
  // step from the device state the previous step left, so it can be launched
  // before that step is collected.
  // nullopt when KV cannot be reserved (nothing was launched). Steps of a
  // slot are collected in launch order; requests carry the host state after
  // the previous collection.
  // track_slots (one recurrent slot per row, or empty) with track_interval:
  // a row whose committed length crosses a multiple of the interval also
  // commits the state at the crossing into its track slot
  // (commit_mamba_states_after_verify with mamba_track_indices).
  [[nodiscard]] std::optional<SpeculativeStep>
  launch_speculative_step(std::span<const std::int64_t> state_slots,
                          std::size_t num_draft_tokens,
                          std::span<const std::int64_t> track_slots = {},
                          std::int64_t track_interval = 0,
                          const SamplingBatchInfo *sampling = nullptr,
                          const std::function<void()> &grammar_barrier = {});
  [[nodiscard]] std::vector<SpeculativeModelOutput>
  peek_speculative_step(const SpeculativeStep &step,
                        std::span<const SpeculativeDecodeRequest> requests);
  [[nodiscard]] std::vector<SpeculativeModelOutput>
  collect_speculative_step(const SpeculativeStep &step,
                           std::span<const SpeculativeDecodeRequest> requests);
  // Largest batch launch_speculative_step accepts.
  [[nodiscard]] std::int64_t max_speculative_step_batch() const;

  // Overlap scheduling for ordinary decode: launch_decode_step runs one decode
  // step whose input tokens are the device state the previous step left, so it
  // can launch before that step is collected. positions[row] is the position
  // the row decodes (its committed length when launched); seed_tokens[row] >= 0
  // starts a row from a host-known token (its first overlapped step), -1
  // continues from the device. With `sampling`, the step's tokens are sampled
  // at once with the runner's Sampler on the device (they are the next step's
  // inputs); without, sample_decode_step samples them later (a grammar batch's
  // delayed sampling). nullopt when KV cannot be reserved (nothing was
  // launched). Steps are collected in launch order. track_slots: per row the
  // recurrent slot that receives the row's state after this step (a
  // prefix-cache track boundary), -1 for none; empty when no row tracks. Under
  // attention DP `mlp_sync` is the batch the launch synchronized: the step is
  // committed, so it launches or throws, never returns nullopt.
  [[nodiscard]] std::optional<DecodeStep>
  launch_decode_step(std::span<const std::int64_t> state_slots,
                     std::span<const std::int64_t> positions,
                     std::span<const std::int64_t> seed_tokens,
                     std::span<const std::int64_t> track_slots,
                     const SamplingBatchInfo *sampling,
                     const DecodeInput *input = nullptr,
                     const ScheduleBatch *mlp_sync = nullptr);
  void sample_decode_step(DecodeStep &step, const SamplingBatchInfo &sampling);
  // The sampled token and logprobs of every row of `step`, in row order
  // (grammar constraints accept the tokens).
  [[nodiscard]] std::vector<SampledToken> collect_decode_step(DecodeStep &step);
  // Largest batch launch_decode_step accepts (0 without decode graphs).
  [[nodiscard]] std::int64_t max_decode_step_batch() const;

  // Stable backend hooks used by the Qwen CUDA graph runner and transitional
  // synchronous compatibility paths.
  [[nodiscard]] at::Tensor
  prefill_logits(const at::Tensor &token_ids, const at::Tensor &positions,
                 const at::Tensor &state_indices,
                 const at::Tensor &recurrent_state_indices = at::Tensor());
  void advance_prefill(const at::Tensor &token_ids, const at::Tensor &positions,
                       const at::Tensor &state_indices,
                       const at::Tensor &recurrent_state_indices = at::Tensor());
  [[nodiscard]] at::Tensor
  decode_logits(const at::Tensor &token_ids, const at::Tensor &positions,
                const at::Tensor &state_indices,
                const at::Tensor &recurrent_state_indices = at::Tensor());
  void advance(const at::Tensor &token_ids, const at::Tensor &positions,
               const at::Tensor &state_indices,
               const at::Tensor &recurrent_state_indices = at::Tensor());
  [[nodiscard]] at::Tensor prepare_decode_ple(const at::Tensor &token_ids,
                                              const at::Tensor &state_indices);
  [[nodiscard]] at::Tensor
  prepare_decode_ple_recurrent(const at::Tensor &token_ids,
                               const at::Tensor &recurrent_state_indices);
  // Device n-gram PLE lookup for an overlapped decode step (recurrent slots).
  [[nodiscard]] at::Tensor
  prepare_decode_ple_device(const at::Tensor &token_ids,
                            const at::Tensor &recurrent_state_indices);
  // [requests, 2] int64: the device n-gram history of each recurrent slot.
  [[nodiscard]] at::Tensor
  prepare_target_verify_ple_context(const at::Tensor &recurrent_state_index);
  [[nodiscard]] at::Tensor
  decode_graph_recurrent_state_indices(const at::Tensor &state_indices) const;
  [[nodiscard]] at::Tensor prepare_decode_ple_token(std::int64_t token_id,
                                                    std::int64_t state_slot);
  [[nodiscard]] at::Tensor decode_greedy_prepared(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
      const at::Tensor &recurrent_state_indices = at::Tensor());
  [[nodiscard]] at::Tensor decode_logits_prepared(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
      const at::Tensor &recurrent_state_indices = at::Tensor(),
      ForwardBatch* attention_batch = nullptr, const QwenDpRows* dp = nullptr);
  [[nodiscard]] QwenTextModelOutput target_verify_output_prepared(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
      const at::Tensor &recurrent_state_indices,
      ForwardBatch& attention_batch, const QwenDpRows* dp = nullptr);
  void prepare_target_verify_graph(std::int64_t token_width);
  [[nodiscard]] std::int64_t speculative_verify_width() const;
  [[nodiscard]] at::Tensor speculative_draft_graph_output(
      const at::Tensor &seed_token, const at::Tensor &positions,
      const at::Tensor &target_hidden_states, const at::Tensor &state_index,
      const SpeculativeStepState &seed_step_state,
      std::size_t num_draft_tokens, std::span<ForwardBatch> attention_batches);
  [[nodiscard]] SpeculativeDraftOutput speculative_extend_graph_output(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &target_hidden_states, const at::Tensor &state_index,
      const at::Tensor &select_index, ForwardBatch& attention_batch);
  [[nodiscard]] SpeculativeStepState speculative_step_state_rows() const;

private:
  friend class QwenEagleDraftWorker;
  // `dp`: an attention-DP forward's rows (forward_dp passes the real-row
  // view of the MLP-synchronized batch).
  [[nodiscard]] ModelRunnerOutput forward_decode(ForwardBatch &batch,
                                                 const QwenDpRows *dp = nullptr);
  // An MLP-synchronized eager batch (ModelRunner::forward_raw's
  // prepare_mlp_sync_batch): attention on this shard's real rows, the DP
  // transports on its padded rows; IDLE joins the peers' exchanges.
  [[nodiscard]] ModelRunnerOutput forward_dp(ForwardBatch &batch);
  // TARGET_VERIFY over a uniform verify input (DFLASH), on the NEXTN verify
  // body with the auxiliary captures.
  [[nodiscard]] ModelRunnerOutput forward_uniform_verify(ForwardBatch &batch);
  [[nodiscard]] bool external_draft() const noexcept {
    return runner_.spec_aux_config().dflash_use_aux_hidden_state;
  }
  [[nodiscard]] ModelRunnerOutput forward_extend(ForwardBatch &batch,
                                                 const QwenDpRows *dp = nullptr);
  [[nodiscard]] ModelRunnerOutput
  forward_split_prefill(ForwardBatch &batch, std::int64_t split_forward_count);
  // The [4, T] layer positions of extend rows [start, start + count): the
  // batch's M-RoPE positions when it carries image requests, else the text
  // layout.
  [[nodiscard]] at::Tensor extend_positions(const ForwardBatch &batch,
                                            std::int64_t start = 0,
                                            std::int64_t count = -1) const;
  void set_mrope_delta(std::int64_t state_slot, std::int64_t delta);
  // Writes the extend rows' host deltas to the device table (forward stream).
  void sync_mrope_deltas(const ForwardBatch &batch);
  [[nodiscard]] std::vector<at::Tensor>
  encode_media(std::span<const MultimodalDataItem *const> items) const;
  // Media rows of an extend batch read as the processor's placeholder token
  // (image or video token) in the n-gram embedding, as text rows read their
  // token: the device ids and their host mirror are rewritten together.
  void use_placeholder_ids(ForwardBatch &batch) const;
  // A track slot's host n-gram history: the working slot's history before
  // this step, advanced by the tokens the step consumed up to the boundary.
  void track_ple_history(std::int64_t working, std::int64_t track,
                         std::span<const std::int64_t> consumed);
  bool speculative_graph_can_run(std::int64_t batch) const;
  std::int64_t eagle_max_batch() const override;
  bool eagle_sequence_ready(std::int64_t slot) const override;
  std::int64_t eagle_recurrent_slot(std::int64_t slot) const override;
  bool eagle_reserve(std::int64_t slot, std::int64_t length) override;
  at::Tensor eagle_draft(const at::Tensor &seeds, const at::Tensor &bases,
                         const at::Tensor &hidden, const at::Tensor &slots,
                         const SpeculativeStepState &state,
                         std::size_t drafts,
                         std::span<const std::int64_t> host_bases) override;
  at::Tensor eagle_positions(const at::Tensor &positions) const override;
  EagleForwardOutput eagle_verify(const at::Tensor &candidates,
                                  const at::Tensor &positions,
                                  const at::Tensor &slots,
                                  const at::Tensor &recurrent_slots) override;
  void eagle_commit_device(const SpeculativeStep &step,
                           const at::Tensor &recurrent_index,
                           const at::Tensor &recurrent_long,
                           const at::Tensor &candidates,
                           const at::Tensor &accepted_steps,
                           const at::Tensor &accept_lens,
                           const at::Tensor &bases, const at::Tensor &accept_index) override;
  EagleForwardOutput eagle_extend(const at::Tensor &predicts,
                                  const at::Tensor &positions,
                                  const at::Tensor &hidden,
                                  const at::Tensor &slots,
                                  const at::Tensor &select_index) override;
  void eagle_commit_host(const SpeculativeStep &step, std::size_t row,
                         std::int64_t previous_length, std::int64_t committed,
                         std::int64_t keep,
                         std::span<const std::int64_t> verified) override;
  void eagle_sync_acceptance(at::Tensor&, at::Tensor&, at::Tensor&) override;
  void eagle_abort(std::int64_t slot) noexcept override;
  // DP attention on MLP-synchronized batches: the round's synchronized request
  // counts; an idle shard joins every phase's exchanges.
  bool eagle_supports_dp() const override { return dp_.has_value() && draft_ != nullptr; }
  void eagle_set_dp_step(const SpeculativeDpStep* step) override;
  void eagle_idle(std::size_t drafts) override;
  // The captured bucket every shard replays this DP round (the padded
  // largest shard request count) when `vote` (the round's MIN-reduced graph
  // vote) allows; nullopt: every shard runs the phase eagerly.
  [[nodiscard]] std::optional<std::int64_t> dp_graph_bucket(bool verify, bool vote) const;

  ModelRunner &runner_;
  QwenModelRuntimeOptions runtime_options_;
  std::filesystem::path model_directory_;
  QwenModelConfig config_;
  TorchCheckpoint checkpoint_;
  QwenKernelArtifacts artifacts_;
  LinearAttnBackendOptions linear_attention_;
  std::int64_t max_sequence_length_ = 0;
  std::int64_t layer_limit_ = 0;
  std::int64_t requested_max_total_tokens_ = 0;
  std::size_t requested_max_running_requests_ = 0;
  std::int64_t requested_max_mamba_cache_size_ = 0;
  double mem_fraction_static_ = 0.0;
  double mamba_full_memory_ratio_ = 0.9;
  bool radix_cache_ = true;
  std::size_t max_running_requests_ = 0;
  // External sequences whose draft KV follows the target's placement.
  std::vector<bool> draft_external_;
  EagleWorker* eagle_worker_ = nullptr;
  QwenEagleDraftWorker* draft_worker_ = nullptr;
  // The synchronized round of the speculative phases launched next (DP).
  const SpeculativeDpStep* dp_step_ = nullptr;
  bool speculative_cuda_graphs_ = false;
  // Startup state carried between ModelRunner phases.
  std::int64_t pre_load_available_ = 0;
  ModelMemoryLayout layout_;
  std::int64_t prefill_capture_tokens_ = 0;
  bool decode_cuda_graphs_ = false;
  c10::MempoolId_t prefill_graph_pool_{0, 0};
  std::int64_t configured_verify_width_ = 1;
  std::optional<ModelMemoryLayout> external_draft_layout_;
  bool target_verify_prepared_ = false;
  // Host mirror: the token each slot's next collected decode step consumed.
  std::vector<std::int64_t> decode_host_input_;
  // The resident vision tower (vision_config), constructed before the
  // language model; null for text-only checkpoints.
  std::unique_ptr<Qwen3VLMoeVisionModel> visual_;
  MultimodalEmbedding mm_embedding_{100 * 1024 * 1024};
  // Per request slot: the processor's M-RoPE delta (0 for text), the device
  // table the positions read (written at each request's extend), the host
  // copy of that table, and the number of slots with a nonzero delta.
  std::vector<std::int64_t> mrope_deltas_;
  at::Tensor mrope_delta_table_;
  std::vector<std::int64_t> mrope_device_deltas_;
  std::int64_t mrope_delta_slots_ = 0;
  std::unique_ptr<QwenTextModelDecode> model_;
  std::optional<QwenDpAttention> dp_;
  std::unique_ptr<SpeculativeAotOps> speculative_ops_;
  SpeculativeDraftModel* draft_ = nullptr;
  // Destroyed first so captured graphs release before the text model.
  std::unique_ptr<QwenDecodeCudaGraphRunner> graphs_;
  std::function<void(std::unique_ptr<EagleDraftWorker>)> draft_worker_sink_;
};

// A ModelRunner running Qwen4Exp from model_directory with its kernel
// package artifacts.
[[nodiscard]] std::unique_ptr<ModelRunner> make_qwen_model_runner(
    const std::filesystem::path &model_directory, QwenKernelArtifacts artifacts,
    std::vector<int> devices, std::int64_t state_slots,
    std::int64_t max_sequence_length, std::int64_t layer_limit = 0,
    std::int64_t max_total_tokens = 0,
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous = nullptr,
    // Recurrent-state slots (max_mamba_cache_size), independent of the
    // request slots; 0 = state_slots - 1 (one per request).
    std::int64_t recurrent_slots = 0,
    double mem_fraction_static = 0.0,
    double mamba_full_memory_ratio = 0.9,
    bool radix_cache = true,
    // The shared Sampler's kernels, --random-seed and --sampling-backend
    // (ModelRunnerConfig); null kernels build no Sampler.
    const PackageKernels *sampling_kernels = nullptr, std::uint64_t random_seed = 0,
    SamplingBackend sampling_backend = SamplingBackend::kFlashInfer,
    LinearAttnBackendOptions linear_attention = {},
    QwenModelRuntimeOptions runtime_options = {},
    std::uint32_t speculative_num_draft_tokens = 0,
    // DFLASH capture layers.
    SpecAuxHiddenStateConfig spec_aux_config = {});

// The Qwen4Exp model of a runner make_qwen_model_runner built.
[[nodiscard]] QwenExecutableModel &qwen_model(ModelRunner &runner);

} // namespace qvac_grid
