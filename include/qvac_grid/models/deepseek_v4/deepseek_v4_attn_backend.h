#pragma once

#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attention.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_metadata.h"

#include <ATen/cuda/CUDAEvent.h>

namespace qvac_grid {
struct DSV4AttentionBackendParameters {
  DeepseekAotOps& ops;
  const DeepseekV4ModelConfig& config;
  DeepseekV4TokenToKvPool& pool;
};

// The graph bucket owns this object; eager forwards own a fresh instance.
struct DSV4BackendMetadata final : AttentionMetadata, IndexerMetadata {
  DSV4AttnMetadata core;
};
struct DSV4PrefillBackendMetadata final : AttentionMetadata, IndexerMetadata {
  DSV4PrefillMetadata core;
};
struct DSV4MetadataInput final : AttentionSpecInput {
  std::shared_ptr<DSV4BackendMetadata> metadata;
  at::Tensor prefix_lens;
};
struct DSV4LowRatioInput : AttentionSpecInput {
  std::shared_ptr<DSV4LowRatioMetadata> metadata;
};
struct DSV4AttentionArgs final : AttentionForwardArgs {
  FlashMlaAot* kernels = nullptr;
  bool paged = false;
  at::Tensor kv, indices, lengths, sink;
  at::Tensor extra_cache, extra_indices, extra_lengths;
  at::Tensor* scheduler = nullptr;
  at::Tensor* splits = nullptr;
  at::Tensor* logsumexp = nullptr;
  std::vector<at::Tensor>* prefill_result = nullptr;
};

// Row limits up to which a captured V4.1 low-ratio layer (compress ratio 0/1/2)
// runs its KV store and compressor/indexer sources on side streams beside the
// query projections. Zero keeps the serial path, as every package without a
// "low_ratio_stream_policy" data file does. The same kernels run on the same
// inputs; only their overlap changes.
struct DeepseekV41LowRatioStreamPolicy {
  std::int64_t decode_max_rows{};
  std::int64_t target_verify_max_rows{};
  bool allows(const DSV4LowRatioMetadata& m, std::int64_t rows, bool capture) const {
    if(!capture || rows<=0 || m.late_tail || m.sparse_prefill)return false;
    if(m.decode)return rows<=decode_max_rows;
    return m.speculative && rows<=target_verify_max_rows;
  }
};
// Parses {"format_version": 1, "decode_max_rows": N, "target_verify_max_rows": M}
// (N, M >= 0).
DeepseekV41LowRatioStreamPolicy deepseek_v41_parse_low_ratio_stream_policy(
    const json::Value& policy);

class DeepseekV4AttnBackend final : public AttentionBackend {
 public:
  DeepseekV4AttnBackend() = default;
  DeepseekV4AttnBackend(DeepseekAotOps& ops,
      const DeepseekV4ModelConfig& config, DeepseekV4TokenToKvPool& pool)
      : ops_(&ops), config_(&config), pool_(&pool) {}
  // Compression/source mechanisms are selected from configuration. Low
  // ratios share this backend and the same RadixAttention dispatch as C4/C128.
  // decoder_swa_bounded_replay: the resolved enable_decoder_swa_bounded_replay;
  // off, every layer runs every row and no late-layer tail (or prefix
  // re-prefill tail) exists. dspark: the server's speculative algorithm is
  // DSpark.
  DeepseekV4AttnBackend(DeepseekV41Parameters&, const json::Value&,
      const PackageKernels&, DeepseekAotOps&, FlashMlaAot&, DeepseekV41KvPool&,
      LinearParallelGroup, std::int64_t, at::Tensor, at::Tensor,
      bool decoder_swa_bounded_replay = true, bool dspark = false, bool fused_indexer_prefill = false);
  DSV4LowRatioMetadata prepare(const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const std::vector<std::int64_t>&, const std::vector<std::int64_t>&,
      bool decode, bool speculative = false) const;
  static void refresh_decode_graph_metadata(DSV4LowRatioMetadata&,
      const DSV4LowRatioMetadata&);
  at::Tensor forward_low_ratio_layer(std::int64_t, const at::Tensor&, ForwardBatch&);
  // forward_low_ratio_layer in two stages: attention without the output
  // projection ([rows, heads, head_dim]), then the projection of a row range
  // of it (inverse RoPE in place, wo_a, wo_b), which a caller may run per
  // row range with the same per-row arithmetic.
  at::Tensor forward_low_ratio_layer_core(std::int64_t, const at::Tensor&, ForwardBatch&);
  at::Tensor project_low_ratio_output(std::int64_t, const at::Tensor& core,
                                      std::int64_t start, std::int64_t rows);
  // forward_low_ratio_layer_core's row-wise head for rows [start, start +
  // rows) of the forward (Q/KV projections, Q RoPE into the forward's query
  // rows, KV store); returns their q_lora. After every row has been prepared,
  // forward_low_ratio_layer_prepared runs the rest (index sources and sparse
  // attention) with the whole input and q_lora.
  at::Tensor prepare_low_ratio_rows(std::int64_t, const at::Tensor& x,
                                    std::int64_t start, std::int64_t rows);
  at::Tensor forward_low_ratio_layer_prepared(std::int64_t, const at::Tensor& x,
                                              const at::Tensor& q_lora, ForwardBatch&);
 private:
  at::Tensor attend_low_ratio(std::int64_t, const at::Tensor& query,
                              DSV4LowRatioMetadata&, ForwardBatch&, bool mega = false);
 public:
  std::int64_t late_layer_start() const;
  std::int64_t prefix_cache_replay_tail_tokens() const;
  void write_tail_source(const at::Tensor&, DSV4LowRatioMetadata&);
  std::pair<at::Tensor, DSV4LowRatioMetadata> prepare_tail(
      const DSV4LowRatioMetadata&, const at::Tensor&, const at::Tensor&,
      const std::vector<bool>& whole = {}) const;
  void forward_low_ratio_sources(std::int64_t,
      const at::Tensor&, const at::Tensor&, const at::Tensor&,
      ForwardBatch&, bool = true, bool = true);
  // Replaces the package's low-ratio side-stream envelope (differential
  // tests drive the side-stream prepare whatever the package ships).
  void set_low_ratio_stream_policy(const DeepseekV41LowRatioStreamPolicy& policy);
  // Computed from the batch alone: prepare_mlp_sync_batch calls it before the
  // forward's metadata exists.
  std::optional<std::int64_t> late_layer_num_tokens(const ForwardBatch&) const override;
  // The planned forward's late-layer rows: the extend tail of this forward's
  // metadata.
  std::int64_t late_layer_tail_rows(const ForwardBatch&) const;
  std::shared_ptr<AttentionMetadata> enter_late_layer_tail(ForwardBatch&);
  void exit_late_layer_tail(const std::shared_ptr<AttentionMetadata>&, ForwardBatch&);
  // Breakable prefill. Captured segments see only the bucket's padded rows; the
  // eager breaks read the live metadata the model binds before every replay.
  // Breaks run on the first positions.numel() rows of their inputs.
  struct PrefillGraphBinding {
    std::shared_ptr<DSV4LowRatioMetadata> full, tail;
    ForwardBatch* batch = nullptr;
  };
  void bind_prefill_graph(PrefillGraphBinding binding) { prefill_graph_ = std::move(binding); }
  void release_prefill_graph() { prefill_graph_ = {}; }
  // Projections and RoPE on the padded rows (padding at position 0), the KV
  // store, sources and attention core as one eager break writing the live rows
  // of a segment-allocated output (padded rows zeroed), then the output
  // projection on the padded rows. Every layer writes its real query heads into
  // the graph's zeroed kernel-width buffer. `tail`: a late layer, on the
  // late-tail metadata.
  at::Tensor forward_low_ratio_layer_prefill_graph(std::int64_t layer,
      const at::Tensor& x, const at::Tensor& positions, bool tail);
  // The last source's compressor over the full live rows (eager break).
  void write_tail_source_prefill_graph(const at::Tensor& input);
  const DSV4PrefillMetadata& prepare_prefill_metadata(const at::Tensor& request_indices,
      const at::Tensor& sequence_lengths, const at::Tensor& extend_lengths,
      std::int64_t tokens, std::optional<double> mem_fraction_static);
  // Every eager batch is planned here. V4/V4.1 build an ordinary batch's host
  // metadata from their request caches inside the model forward, which binds
  // it; such a batch carries no staged input and needs no plan here.
  void init_forward_metadata(ForwardBatch&) override;
  void init_forward_metadata_out_graph(ForwardBatch&, bool = false) override;
  void init_forward_metadata_in_graph(ForwardBatch&) override;
  void on_after_cuda_graph_warmup() override;
  IndexerMetadata* get_indexer_metadata(std::int64_t, ForwardBatch&) override {
    return dynamic_cast<IndexerMetadata*>(forward_metadata.get());
  }
  std::int64_t get_cuda_graph_seq_len_fill_value() const override { return 1; }
  at::Tensor forward(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  at::Tensor forward_decode(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  at::Tensor forward_extend(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
 private:
  struct LowRatioState {
    LowRatioState(const PackageKernels& kernels, DeepseekAotOps& ops)
        : paged_(kernels, ops), cache_(kernels) {}
  const PackageKernels* kernels_;
  FlashMlaAot* flash_;
  DeepseekV41KvPool* pool_;
  std::int64_t page_,window_,topk_,candidate_layer_,candidate_blocks_,candidate_block_size_;
  std::int64_t last_source_{-1};
  bool bounded_replay_{true};
  bool dspark_{false};
  double eps_;
  bool dump_rank_{};
  // SM100 MegaAttention for full-row sparse prefill; the core output is its
  // FP8 tensor and mega_sf_ the matching scales.
  bool mega_{};
  at::Tensor mega_sf_,mega_projected_;
  // freqs_ as FlashMLA's [cos(R/2) | sin(R/2)] rows; freqs_ interleaves pairs.
  std::array<at::Tensor,2> mega_cos_sin_;
  std::array<at::Tensor,2> freqs_;
  std::vector<std::int64_t> ratios_;
  std::vector<std::unique_ptr<DeepseekV41MqaProjections>> projections_;
  std::vector<std::unique_ptr<DeepseekV41SourceLayer>> sources_;
  std::vector<std::unique_ptr<DeepseekV41Indexer>> indexers_;
  DeepseekV41PagedIndexer paged_;
  DeepseekV41CacheOps cache_;
  DeepseekV41LowRatioStreamPolicy stream_policy_;
  // Fork/join points of the side-stream prepare, reused by every layer.
  at::cuda::CUDAEvent input_ready_, qkv_ready_, q_lora_ready_, kv_done_, sources_done_;
  // For the package's SM100 DeepGEMM indexer, each ratio's first layer
  // rebuilds its forward plan.
  std::unique_ptr<DeepseekV41DeepGemmIndexer> deep_gemm_;
  std::array<std::int64_t,3> first_index_layer_{-1,-1,-1};
  // Use SM100 swap-AB decode when the package selects
  // "dsv41_decode_attention"; otherwise use FlashMLA.
  std::unique_ptr<DeepseekV41SwapabAttention> swapab_;

  };
  std::shared_ptr<LowRatioState> low_;
  PrefillGraphBinding prefill_graph_;
  // Zero-padded query buffer for captured layers: one buffer
  // sized by the largest bucket (captured first), shared by every layer.
  AttentionHeadPadding prefill_graph_padding_;
  void index(std::int64_t, const at::Tensor&, const at::Tensor&, DSV4LowRatioMetadata&);
  DeepseekV4MqaPrepared prepare_low_ratio_multi_stream(std::int64_t layer,
      const at::Tensor& x, DSV4LowRatioMetadata&, ForwardBatch&, bool mega = false);
  void prefill_graph_attention(std::int64_t layer, bool tail,
      const std::vector<at::Tensor>& inputs);
  DeepseekAotOps* ops_ = nullptr;
  const DeepseekV4ModelConfig* config_ = nullptr;
  DeepseekV4TokenToKvPool* pool_ = nullptr;
};

std::unique_ptr<AttentionBackend> make_dsv4_attention_backend(
    DeepseekAotOps&, const DeepseekV4ModelConfig&, DeepseekV4TokenToKvPool&,
    bool draft = false);

}  // namespace qvac_grid
