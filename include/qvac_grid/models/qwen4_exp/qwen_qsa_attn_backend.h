#pragma once

#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_indexer.h"

namespace qvac_grid {

class QwenQsaAttentionDecode;
struct QsaForwardArgs final : AttentionForwardArgs {
  enum class Kind { Decode, SinglePrefill, PackedPrefill };
  QwenQsaAttentionDecode* core = nullptr;
  Kind kind = Kind::Decode;
  ForwardMode forward_mode = ForwardMode::EXTEND;
  at::Tensor gate, positions, request_indices, selected_tokens;
  const QwenQsaDecodeGraphMetadata* graph_metadata = nullptr;
  std::int64_t state_slot = 0, prefix_tokens = 0, total_tokens = 0;
  const std::vector<std::int32_t>* start_locs = nullptr;
  const std::vector<std::int32_t>* sequence_lens = nullptr;
  const std::vector<std::int64_t>* state_slots = nullptr;
  QsaExtendPlan* extend_plan = nullptr;
};

// QSA graph inputs are rank-local views of ForwardBatch. Their tensors are
// owned by the caller's graph buffers, never copied to the host here.
struct QsaIndexerMetadata;
struct QsaMetadataInput final : AttentionSpecInput {
  std::vector<at::Tensor> positions;
  std::vector<at::Tensor> request_indices;
  // Graph buckets own their captured tensors until graph teardown.
  std::vector<int> devices;
  bool graph_owned = false;
  std::shared_ptr<QsaIndexerMetadata> captured_metadata;
  // Rows per request of a speculative phase (draft decode 1, TARGET_VERIFY and
  // DRAFT_EXTEND_V2 the verify width); zero for ordinary batches. Draft phases
  // (EagleDraftInput) never relabel.
  std::int64_t width = 0;
  bool draft = false;
  std::int64_t num_tokens_per_req() const noexcept override { return width; }
  bool is_draft_input() const noexcept override { return draft; }
};

struct QsaIndexerMetadata final : AttentionMetadata, IndexerMetadata {
  std::vector<QwenQsaDecodeGraphMetadata> ranks;
  std::vector<at::Tensor> row_request_indices;
};

class QsaAttnBackend final : public AttentionBackend {
 public:
  at::Tensor forward_decode(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  at::Tensor forward_extend(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  void bind_pools(std::span<const std::shared_ptr<PagedAttentionKvPool>> pools,
                  std::span<const int> devices);
  bool has_paged_builders(std::size_t ranks) const noexcept {
    return builders_.size() == ranks;
  }
  // Every eager batch is planned here. Qwen4Exp's eager QSA layers build their
  // indexer metadata from the layer inputs, so an ordinary eager batch without
  // staged QSA inputs needs no backend plan.
  void init_forward_metadata(ForwardBatch&) override;
  void init_forward_metadata_out_graph(ForwardBatch&, bool = false) override;
  void init_forward_metadata_in_graph(ForwardBatch&) override;
  void on_after_cuda_graph_warmup() override;
  IndexerMetadata* get_indexer_metadata(std::int64_t, ForwardBatch&) override;
  std::int64_t get_cuda_graph_seq_len_fill_value() const override { return 1; }

 private:
  std::vector<std::unique_ptr<QwenQsaGraphMetadataBuilder>> builders_;
  std::weak_ptr<QsaMetadataInput> active_graph_input_;
};

std::unique_ptr<AttentionBackend> make_qsa_attention_backend(
    std::vector<std::int64_t> full_layers, QsaAttnBackend*& qsa);
std::unique_ptr<AttentionBackend> make_qsa_draft_attention_backend(
    QsaAttnBackend*& qsa);
std::vector<std::unique_ptr<AttentionBackend>> make_qsa_draft_decode_backends(
    std::int64_t steps);

}  // namespace qvac_grid
