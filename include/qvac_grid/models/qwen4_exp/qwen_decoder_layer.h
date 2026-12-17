#pragma once
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include "qvac_grid/layers/attention/gated_delta_net.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_decoder_layer.h"
#include "qvac_grid/models/qwen4_exp/qwen_extend_track.h"
#include "qvac_grid/models/qwen4_exp/qwen_prefill_batch.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <span>
#include <memory>
#include <string>
#include <optional>
#include <vector>

#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/models/qwen4_exp/qwen_hyperconnection.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen_moe_sublayer.h"
#include "qvac_grid/models/qwen4_exp/qwen_ple.h"
#include "qvac_grid/models/qwen4_exp/qwen_tp_gated_delta.h"
#include "qvac_grid/models/qwen4_exp/qwen_tp_qsa_attention.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

class QwenDpRows;

enum class QwenAttentionKind { GatedDelta, Qsa };

struct QwenKernelArtifacts {
  std::string common_ops;
  std::string qsa_indexer_module;
  std::string flash_attention_ops;
  std::string trtllm_communication_module;
};

struct QwenDecoderLayerOutput {
  at::Tensor branches;
  at::Tensor attention_input;
  at::Tensor attention_output;
};

struct QwenDecoderLayerRanksOutput {
  std::vector<at::Tensor> branches;
  std::vector<at::Tensor> attention_inputs;
  std::vector<at::Tensor> attention_outputs;
};


// The Qwen4 extension replaces the dense residual/norm/MLP policy while
// retaining Qwen3.5's decoder attention ownership.
// QSA and GDN keep their own pool/batch adapters.
struct Qwen4ExpLayerExtensionMixin {
  virtual ~Qwen4ExpLayerExtensionMixin() = default;
  std::vector<std::unique_ptr<QwenHyperConnection>> attention_hyperconnections;
  std::unique_ptr<QwenMoeSublayer> mlp;
  std::vector<std::unique_ptr<QwenPleDecode>> ple;

  // PLE belongs to the decoder extension. The batch adapter passes live
  // metadata; graph breaks retain it by reference for replay.
  [[nodiscard]] std::vector<at::Tensor> add_ple_decode(
      const std::vector<at::Tensor>& branches,
      const std::vector<at::Tensor>& states, const at::Tensor& token_ids,
      const at::Tensor& embedding, const QwenDpRows* dp = nullptr) const;
  [[nodiscard]] std::vector<at::Tensor> add_ple_extend(
      const std::vector<at::Tensor>& branches,
      const std::vector<at::Tensor>& token_ids,
      const std::vector<at::Tensor>& states, const QwenExtendTrack* track) const;
  [[nodiscard]] at::Tensor add_ple_extend(const at::Tensor& branches,
      const at::Tensor& token_ids, const at::Tensor& states) const;
  [[nodiscard]] std::vector<at::Tensor> add_ple_packed_extend(
      const std::vector<at::Tensor>& branches,
      const std::vector<at::Tensor>& token_ids,
      const std::vector<at::Tensor>& states,
      const QwenPackedPrefillMetadata& metadata,
      const QwenDpRows* dp = nullptr) const;
  [[nodiscard]] std::vector<at::Tensor> add_ple_verify(
      const std::vector<at::Tensor>& branches, const at::Tensor& token_ids,
      const at::Tensor& embedding,
      const std::vector<at::Tensor>& states, const QwenDpRows* dp = nullptr) const;
  [[nodiscard]] std::vector<at::Tensor> add_ple_breakable_extend(
      const std::vector<at::Tensor>& branches, const QwenPrefillBatch& batch) const;

  // The extension owns the attention HC preparation and residual combination.
  // PLE metadata preparation remains in the serving adapter; attention's TP
  // reduction and the MLP HC stages keep their current owners.
  struct AttentionInputs {
    std::vector<QwenHyperMixOutput> mix;
    std::vector<at::Tensor> hidden;
  };
  [[nodiscard]] AttentionInputs attn_mix(
      const std::vector<at::Tensor>& sources) const;
  [[nodiscard]] std::vector<at::Tensor> attn_combine(
      const std::vector<at::Tensor>& outputs,
      const std::vector<QwenHyperMixOutput>& mix) const;

};

class Qwen4ExpLinearDecoderLayer final
    : public Qwen3_5LinearDecoderLayer<QwenTensorParallelGatedDelta,
                                       Qwen4ExpLayerExtensionMixin> {
public:
  using Qwen3_5LinearDecoderLayer::Qwen3_5LinearDecoderLayer;
};

class Qwen4ExpAttentionDecoderLayer final
    : public Qwen3_5AttentionDecoderLayer<QwenTensorParallelQsaAttention,
                                          Qwen4ExpLayerExtensionMixin> {
public:
  using Qwen3_5AttentionDecoderLayer::Qwen3_5AttentionDecoderLayer;
};

// Complete checkpoint-backed decode path for one Qwen4Exp transformer layer:
// attention hyperconnection, either TP GatedDeltaNet or TP QSA, then the
// distributed routed/shared-expert MLP hyperconnection.
class QwenDecoderLayerDecode final {
public:
  QwenDecoderLayerDecode(
      TorchCheckpoint &checkpoint, const QwenModelConfig &config,
      std::int64_t layer_index, QwenAttentionKind attention_kind,
      const QwenKernelArtifacts &artifacts, std::vector<int> devices,
      std::int64_t state_slots, std::int64_t max_sequence_length,
      std::shared_ptr<NcclGroup> group = nullptr,
      std::vector<std::shared_ptr<PagedAttentionKvPool>> kv_pools = {},
      std::vector<std::shared_ptr<MambaStatePool>> state_pools = {},
      std::string layer_prefix = {}, bool defer_memory_pools = false,
      LinearAttnBackendOptions linear_attention = {}, QwenWeightRegistries *weights = nullptr, std::int64_t max_prefill_tokens = 16384,
      std::int64_t verify_width = 1,
      // The attention-TP group attention (QSA/GDN) partitions its heads over;
      // null: `group` (attention DP 1).
      std::shared_ptr<NcclGroup> attention_group = nullptr);

  void register_memory_pools(
      std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools,
      std::span<const std::shared_ptr<MambaStatePool>> state_pools);
  void bind_memory_pool_storage();

  // QwenHyperConnection::set_next_mix across layers. attention_mix() is the
  // hyperconnection that reads this layer's input unchanged: null when a PLE
  // embedding joins the streams first or the layer holds several ranks.
  // set_next_mix() names the reader of this layer's output (the next layer's
  // attention_mix() or the model's final mixer).
  [[nodiscard]] const QwenHyperConnection* attention_mix() const;
  void set_next_mix(const QwenHyperConnection* next);

  [[nodiscard]] std::vector<at::Tensor> forward_breakable_prefill(
      const std::vector<at::Tensor> &branches,
      const std::vector<at::Tensor> &positions, const QwenPrefillBatch &batch);
  void release_prefill_bridges();
  void reserve_ple_prefill_workspace(std::int64_t tokens);
  void reset_state();
  void prepare_sequence(std::int64_t state_slot, std::int64_t prefix_length,
                        std::int64_t recurrent_state_slot = -1);

  [[nodiscard]] at::Tensor
  prepare_ple_embedding(const at::Tensor &token_ids,
                        const at::Tensor &state_indices);
  [[nodiscard]] at::Tensor
  prepare_ple_embedding_device(const at::Tensor &token_ids,
                               const at::Tensor &state_indices);
  [[nodiscard]] at::Tensor prepare_ple_embedding_token(std::int64_t token_id,
                                                       std::int64_t state_slot);
  void advance_ple_history(std::int64_t state_slot,
                           std::span<const std::int64_t> tokens);
  void upload_ple_history(std::int64_t state_slot);
  void reserve_ple_verify_context(std::int64_t rows, std::int64_t steps);
  void write_ple_verify_context(const at::Tensor &state_slots, const at::Tensor &tokens);
  [[nodiscard]] at::Tensor
  target_verify_ple_context(const at::Tensor &state_slots);
  void advance_ple_history_device(const at::Tensor &state_slots,
                                  const at::Tensor &tokens,
                                  const at::Tensor &counts);

  [[nodiscard]] QwenDecoderLayerOutput
  forward(const at::Tensor &branch_states, const at::Tensor &positions,
          const at::Tensor &state_indices,
          const at::Tensor &token_ids = at::Tensor(),
          const at::Tensor &prepared_ple_embedding = at::Tensor());

  [[nodiscard]] QwenDecoderLayerRanksOutput forward_ranks(
      const std::vector<at::Tensor> &branch_states,
      const std::vector<at::Tensor> &positions,
      const std::vector<at::Tensor> &state_indices,
      const at::Tensor &token_ids = at::Tensor(),
      const at::Tensor &prepared_ple_embedding = at::Tensor(),
      const std::vector<QwenQsaDecodeGraphMetadata> *qsa_graph_metadata =
          nullptr,
      const std::vector<at::Tensor> *recurrent_state_indices = nullptr,
      const std::vector<at::Tensor> *reused_qsa_selected_tokens = nullptr,
      const QwenDpRows *dp = nullptr);
  // The layer forward on an empty attention-DP shard: no attention, the PLE
  // lookup and the FFN boundary with its peers' rows.
  void forward_idle(const QwenDpRows &dp);

  [[nodiscard]] std::vector<at::Tensor> qsa_selected_tokens() const;

  [[nodiscard]] QwenDecoderLayerOutput
  forward_prefill(const at::Tensor &branch_states, const at::Tensor &positions,
                  const at::Tensor &state_indices,
                  const at::Tensor &token_ids = at::Tensor());

  [[nodiscard]] QwenDecoderLayerRanksOutput forward_prefill_ranks(
      const std::vector<at::Tensor> &branch_states,
      const std::vector<at::Tensor> &positions,
      const std::vector<at::Tensor> &state_indices,
      const std::vector<at::Tensor> &token_ids, std::int64_t state_slot,
      const std::vector<at::Tensor> *recurrent_state_indices = nullptr,
      std::int64_t recurrent_state_slot = -1,
      const QwenExtendTrack *track = nullptr,
      const std::vector<GatedDeltaExtendTrack> *gdn_tracks = nullptr);
  // The GDN chunk-state source for extend tracking; empty for QSA layers.
  [[nodiscard]] std::optional<ChunkStateLayout> chunk_state_layout() const;

  void prepare_target_verify_graph(std::int64_t token_width,
                                   std::int64_t max_requests);
  [[nodiscard]] QwenDecoderLayerRanksOutput forward_target_verify_graph_ranks(
      const std::vector<at::Tensor> &branch_states,
      const std::vector<at::Tensor> &positions,
      const std::vector<at::Tensor> &state_indices,
      const at::Tensor &token_ids,
      const at::Tensor &prepared_ple_embedding,
      const std::vector<at::Tensor> &recurrent_state_indices,
      const std::vector<QwenQsaDecodeGraphMetadata> *qsa_graph_metadata =
          nullptr,
      const std::vector<at::Tensor> *qsa_row_state_indices = nullptr,
      ForwardMode forward_mode = ForwardMode::TARGET_VERIFY,
      const QwenDpRows *dp = nullptr);

  [[nodiscard]] QwenDecoderLayerRanksOutput forward_prefill_packed_ranks(
      const std::vector<at::Tensor> &branch_states,
      const std::vector<at::Tensor> &positions,
      const std::vector<at::Tensor> &state_indices,
      const std::vector<at::Tensor> &token_ids,
      const QwenPackedPrefillMetadata &metadata,
      const std::vector<at::Tensor> *recurrent_state_indices = nullptr,
      const QwenDpRows *dp = nullptr);

private:
  std::int64_t layer_index_;
  std::int64_t hidden_size_;
  std::int64_t hc_count_;
  QwenAttentionKind attention_kind_;
  std::int64_t world_size_;
  std::vector<int> devices_;
  std::unique_ptr<Qwen4ExpLayerExtensionMixin> layer_;
  // Non-owning views used by the batch/state adapter, exactly one is set.
  QwenTensorParallelGatedDelta* gated_delta_ = nullptr;
  QwenTensorParallelQsaAttention* qsa_ = nullptr;
};

} // namespace qvac_grid
