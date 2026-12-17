#pragma once
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"
#include "qvac_grid/model_executor/cuda_graph_init.h"

#include "qvac_grid/models/qwen4_exp/qwen_extend_track.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <span>
#include <memory>
#include <optional>
#include <vector>

#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/models/qwen4_exp/qwen_decoder_layer.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_boundary.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {
class ModelRunner;
class QwenDpRows;

// The groups a Qwen4Exp target partitions over beyond its TP group: QSA/GDN
// heads over attention TP, the token embedding over attention TP under
// attention DP, and the LM head over attention TP with --enable-dp-lm-head.
// Null members: the TP group (attention DP 1).
struct QwenAttentionGroups {
  std::shared_ptr<NcclGroup> attention, embedding, head;
};

struct QwenTextModelOutput {
  at::Tensor logits;
  // Hyperconnection branches before the model-level final mixer. EAGLE/MTP
  // consumes this exact target representation.
  at::Tensor hidden_states;
  // DFLASH auxiliary captures (set_aux_capture_layers), concatenated in
  // layer order; undefined when none are configured.
  at::Tensor aux_hidden_states;
};

// Stateful text-only Qwen4Exp graph. Layer count, attention kinds and PLE
// placement are taken from the checkpoint configuration.
class QwenTextModelDecode final : private PrefillCudaGraphModel {
public:
  QwenTextModelDecode(
      TorchCheckpoint &checkpoint, const QwenModelConfig &config,
      const QwenKernelArtifacts &artifacts, std::vector<int> devices,
      std::int64_t state_slots, std::int64_t max_sequence_length,
      std::int64_t layer_limit = 0,
      std::vector<std::shared_ptr<PagedAttentionKvPool>> kv_pools = {},
      std::vector<std::shared_ptr<MambaStatePool>> state_pools = {},
      std::shared_ptr<NcclGroup> group = nullptr,
      bool defer_memory_pools = false,
      LinearAttnBackendOptions linear_attention = {},
      std::int64_t sequence_capacity = 0, std::int64_t max_prefill_tokens = 16384,
      std::int64_t verify_width = 1, QwenAttentionGroups attention_groups = {});

  std::unique_ptr<AttentionBackend> release_attention_backend() {
    return std::move(owned_attention_backend_);
  }

  // A profiled worker loads every weight first, then registers all layers,
  // allocates the shared pools once, and finally binds their tensor views.
  void bind_memory_pools(
      std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools,
      std::span<const std::shared_ptr<MambaStatePool>> state_pools);

  // The breakable prefill graphs ModelRunner::init_cuda_graphs builds;
  // `pool` is the graph memory pool shared with the other prefill graph
  // runners (one global graph memory pool).
  [[nodiscard]] CudaGraphInit::Prefill prefill_graph_init(
      std::vector<std::int64_t> buckets, std::int64_t max_live_tokens,
      c10::MempoolId_t pool);
  void release_prefill_graphs();
  void set_prefill_graph_tokens(std::int64_t tokens) { prefill_graph_tokens_ = tokens; }
  // The next prefill's input embeddings ([tokens, hidden] on the first
  // device): the merged text and image rows of an image prefill. They
  // replace that prefill's token embedding, and the prefill runs eagerly.
  void set_prefill_input_embeds(at::Tensor embeds) { prefill_input_embeds_ = std::move(embeds); }
  [[nodiscard]] std::uint64_t prefill_graph_replays() const {
    return prefill_graph_runner_ ? prefill_graph_runner_->breakable_replays() : 0;
  }
  void reset_state();
  void prepare_sequence(std::int64_t state_slot, std::int64_t prefix_length,
                        std::int64_t recurrent_state_slot = -1);

  [[nodiscard]] at::Tensor prepare_decode_ple(const at::Tensor &token_ids,
                                              const at::Tensor &state_indices);
  [[nodiscard]] at::Tensor prepare_decode_ple_device(const at::Tensor &token_ids,
                                                      const at::Tensor &state_indices);
  [[nodiscard]] at::Tensor prepare_decode_ple_token(std::int64_t token_id,
                                                    std::int64_t state_slot);
  // Device n-gram history mirror for speculative decoding
  // (QwenPleDecode::upload_history and friends), by recurrent slot.
  void upload_ple_history(std::int64_t state_slot);
  void reserve_ple_verify_context(std::int64_t rows, std::int64_t steps);
  void write_ple_verify_context(const at::Tensor &state_slots, const at::Tensor &tokens);
  [[nodiscard]] at::Tensor
  target_verify_ple_context(const at::Tensor &state_slots);
  void advance_ple_history_device(const at::Tensor &state_slots,
                                  const at::Tensor &tokens,
                                  const at::Tensor &counts);
  // Append the tokens a speculative commit consumed to the PLE n-gram
  // history of the recurrent slot.
  void advance_ple_history(std::int64_t state_slot,
                           std::span<const std::int64_t> tokens);

  [[nodiscard]] at::Tensor
  decode_logits(const at::Tensor &token_ids, const at::Tensor &positions,
                const at::Tensor &state_indices,
                const at::Tensor &recurrent_state_indices = at::Tensor());
  [[nodiscard]] QwenTextModelOutput
  decode_output(const at::Tensor &token_ids, const at::Tensor &positions,
                const at::Tensor &state_indices,
                const at::Tensor &recurrent_state_indices = at::Tensor());
  [[nodiscard]] QwenTextModelOutput decode_output_prepared(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
      const at::Tensor &recurrent_state_indices = at::Tensor());
  // TARGET_VERIFY graphs of token_width rows per request, for up to
  // max_requests requests.
  void prepare_target_verify_graph(std::int64_t token_width,
                                   std::int64_t max_requests);
  [[nodiscard]] QwenTextModelOutput target_verify_output_prepared(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
      const at::Tensor &recurrent_state_indices,
      ForwardBatch& attention_batch, const QwenDpRows* dp = nullptr);
  // `dp`: this forward's attention-DP rows (an MLP-synchronized eager batch
  // or a DP decode graph's static batch); logits return to this shard.
  [[nodiscard]] at::Tensor decode_logits_prepared(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
      const at::Tensor &recurrent_state_indices = at::Tensor(),
      ForwardBatch* attention_batch = nullptr, const QwenDpRows* dp = nullptr);
  // The forward on an empty attention-DP shard (ForwardMode IDLE): every
  // layer's PLE lookup and FFN boundary, then the DP logits exchange.
  void forward_idle(const QwenDpRows &dp);
  [[nodiscard]] at::Tensor
  prefill_logits(const at::Tensor &token_ids, const at::Tensor &positions,
                 const at::Tensor &state_indices,
                 const at::Tensor &recurrent_state_indices = at::Tensor(),
                 const at::Tensor &host_input_ids = {});
  [[nodiscard]] at::Tensor
  prefill_all_logits(const at::Tensor &token_ids, const at::Tensor &positions,
                     const at::Tensor &state_indices,
                     const at::Tensor &recurrent_state_indices = at::Tensor());
  [[nodiscard]] QwenTextModelOutput
  prefill_output(const at::Tensor &token_ids, const at::Tensor &positions,
                 const at::Tensor &state_indices, bool all_logits,
                 const at::Tensor &recurrent_state_indices = at::Tensor(),
                 const at::Tensor &host_input_ids = {});
  [[nodiscard]] at::Tensor embed_tokens(const at::Tensor &token_ids) const;
  [[nodiscard]] at::Tensor embed_base_tokens(const at::Tensor &token_ids) const;
  [[nodiscard]] at::Tensor head_logits(const at::Tensor &hidden_states) const;
  // The LM head of already mixed rows under attention DP (the MTP draft's
  // shared head, with the batch's DP counts).
  [[nodiscard]] at::Tensor dp_head_logits(const at::Tensor &hidden_states,
                                          const QwenDpRows &dp) const;
  void set_logits_gatherer(std::shared_ptr<MultimemAllGatherer> gatherer) {
    boundary_->set_logits_gatherer(std::move(gatherer));
  }
  [[nodiscard]] at::Tensor
  prefill_packed_logits(const at::Tensor &token_ids,
                        const at::Tensor &positions,
                        const at::Tensor &state_indices,
                        const at::Tensor &recurrent_state_indices,
                        const QwenPackedPrefillMetadata &metadata,
                        const at::Tensor &extend_seq_lens,
                        const QwenDpRows *dp = nullptr);
  [[nodiscard]] QwenTextModelOutput prefill_packed_output(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &state_indices,
      const at::Tensor &recurrent_state_indices,
      const QwenPackedPrefillMetadata &metadata,
      const at::Tensor &extend_seq_lens, const QwenDpRows *dp = nullptr);

  // Layer-range API used by native split prefill. Branch tensors remain
  // rank-local between calls; no weights or activations cross through CPU.
  [[nodiscard]] std::vector<at::Tensor>
  begin_prefill_layers(const at::Tensor &token_ids);
  void advance_prefill_layers(
      std::vector<at::Tensor> &branches, const at::Tensor &token_ids,
      const at::Tensor &positions, const at::Tensor &state_indices,
      std::int64_t begin_layer, std::int64_t end_layer,
      const at::Tensor &recurrent_state_indices = at::Tensor());
  [[nodiscard]] at::Tensor
  prefill_logits_from_branches(const std::vector<at::Tensor> &branches,
                               bool all_tokens);
  void
  advance_prefill(const at::Tensor &token_ids, const at::Tensor &positions,
                  const at::Tensor &state_indices,
                  const at::Tensor &recurrent_state_indices = at::Tensor());
  void advance(const at::Tensor &token_ids, const at::Tensor &positions,
               const at::Tensor &state_indices,
               const at::Tensor &recurrent_state_indices = at::Tensor());
  [[nodiscard]] at::Tensor
  decode_greedy(const at::Tensor &token_ids, const at::Tensor &positions,
                const at::Tensor &state_indices,
                const at::Tensor &recurrent_state_indices = at::Tensor());
  [[nodiscard]] at::Tensor decode_greedy_prepared(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
      const at::Tensor &recurrent_state_indices = at::Tensor());
  [[nodiscard]] std::int64_t layer_count() const;
  [[nodiscard]] std::size_t device_count() const noexcept {
    return devices_.size();
  }
  // ForwardBatch.mamba_track_* of the next extend: the next single or
  // packed prefill run (prefill_*_logits / prefill_*_output) snapshots each
  // tracked row's GDN and PLE state into its track slot, and consumes it.
  void set_extend_track(std::optional<QwenExtendTrack> track) {
    extend_track_ = std::move(track);
  }
  // DFLASH target capture: after each listed zero-based layer, the stream state
  // averaged over hc_count. Set once before graph capture; every later forward
  // that returns hidden states also returns these.
  void set_aux_capture_layers(std::span<const std::int64_t> layer_ids);
  [[nodiscard]] const QwenModelBoundary &boundary() const { return *boundary_; }
  [[nodiscard]] bool aux_capture_enabled() const noexcept { return aux_capture_count_ > 0; }

private:
  // Captures are kept only inside an output-returning forward (AuxScope);
  // graph_output captures are prefill graph outputs, kept for every replay.
  struct AuxScope {
    explicit AuxScope(QwenTextModelDecode &model);
    ~AuxScope();
    QwenTextModelDecode &model_;
  };
  void capture_aux(std::size_t layer, const at::Tensor &branches, bool graph_output = false);
  [[nodiscard]] at::Tensor take_aux();
  QwenWeightRegistries weight_parameters_;
  void load_weights(TorchCheckpoint &checkpoint);
  void capture_prefill_shape(std::int64_t padded, std::int64_t live) override;
  void finish_prefill_capture() override;
  [[nodiscard]] at::Tensor run_breakable_prefill(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &states, const at::Tensor &recurrent_states,
      const QwenPackedPrefillMetadata &metadata, std::int64_t padded,
      bool capture_scratch = false);

  // Each rank's GDN track indices for rows of extend_lens tokens whose
  // working recurrent slots are working_slots; empty when nothing is tracked.
  [[nodiscard]] std::vector<GatedDeltaExtendTrack>
  gdn_extend_tracks(const QwenExtendTrack &track, const std::vector<std::int64_t> &extend_lens,
                    const std::vector<std::int64_t> &working_slots) const;
  [[nodiscard]] at::Tensor
  run_layers(const at::Tensor &token_ids, const at::Tensor &positions,
             const at::Tensor &state_indices,
             const at::Tensor &prepared_ple_embedding = at::Tensor(),
             const at::Tensor &recurrent_state_indices = at::Tensor(),
             ForwardBatch* prepared_attention_batch = nullptr,
             const QwenDpRows* dp = nullptr);
  [[nodiscard]] at::Tensor
  run_layers_prefill(const at::Tensor &token_ids, const at::Tensor &positions,
                     const at::Tensor &state_indices,
                     const at::Tensor &recurrent_state_indices = at::Tensor(),
                     const at::Tensor &host_input_ids = {});
  [[nodiscard]] at::Tensor
  run_layers_prefill_packed(const at::Tensor &token_ids,
                            const at::Tensor &positions,
                            const at::Tensor &state_indices,
                            const at::Tensor &recurrent_state_indices,
                            const QwenPackedPrefillMetadata &metadata,
                            const QwenDpRows *dp = nullptr);
  std::vector<int> devices_;
  std::int64_t hc_count_ = 1, hidden_size_ = 0;
  std::vector<bool> aux_capture_layers_;
  std::int64_t aux_capture_count_ = 0;
  bool aux_active_ = false;
  std::vector<at::Tensor> aux_captured_;
  std::int64_t ple_layer_index_ = -1;
  std::int64_t conv_state_len_ = 0;  // linear_conv_kernel_dim - 1
  std::optional<QwenExtendTrack> extend_track_;
  std::shared_ptr<NcclGroup> group_;
  // The attention-TP group (group_ at attention DP 1).
  std::shared_ptr<NcclGroup> attention_group_;
  std::unique_ptr<QwenModelBoundary> boundary_;
  std::vector<std::unique_ptr<QwenDecoderLayerDecode>> layers_;
  std::unique_ptr<AttentionBackend> owned_attention_backend_;
  AttentionBackend* attention_backend_ = nullptr;
  QsaAttnBackend* qsa_backend_ = nullptr;
  QwenPrefillBatch prefill_batch_;
  std::int64_t prefill_graph_tokens_ = 0;
  at::Tensor prefill_input_embeds_;
  // Release graph executables before their live metadata, bridges and layers.
  PrefillCudaGraphRunner* prefill_graph_runner_ = nullptr;
};

} // namespace qvac_grid
