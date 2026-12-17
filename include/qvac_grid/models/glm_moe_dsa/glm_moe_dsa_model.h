#pragma once
#include <c10/cuda/CUDAStream.h>
#include <optional>

#include "qvac_grid/layers/moe/moe_gate.h"
#include "qvac_grid/layers/moe/topk.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_parameters.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_seams.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/layers/rotary_embedding.h"

#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace qvac_grid {

class AutotuneTable;
class MultimemAllGatherer;
class NcclGroup;
class PackageKernels;

// Everything a rank's GLM-5.3 modules need besides their loaded parameters.
struct GlmMoeDsaModelContext {
  std::shared_ptr<PackageKernels> kernels;
  const AutotuneTable* tuning = nullptr;
  at::Device device = at::Device(at::kCUDA, 0);
  LinearParallelGroup tp;
  // Sum over the TP group (tensor_model_parallel_all_reduce).
  std::function<at::Tensor(const at::Tensor&)> all_reduce;
  // LayerCommunicator's FlashInfer all-reduce fusion
  // (flashinfer_allreduce_residual_rmsnorm): reduces hidden in place into
  // RMSNorm(sum + residual) * gamma and updates residual; returns false
  // when the fusion does not apply to this many tokens (no workspace,
  // 0 or more than FUSE_ALLREDUCE_MAX_BATCH_SIZE tokens).
  std::function<bool(std::int64_t tokens)> fuse_allreduce;
  std::function<void(at::Tensor& hidden, at::Tensor& residual, const at::Tensor& gamma)>
      allreduce_residual_rmsnorm;
  // Logits gather across vocabulary shards (LogitsProcessor).
  std::shared_ptr<NcclGroup> group;
  std::shared_ptr<MultimemAllGatherer> gatherer;
  // Attention data parallelism (--attn-dp-size > 1): the attention
  // projections, indexer and KV pools hold this rank's DP shard and shard heads
  // over the attention-TP group (attn_tp); dense and MoE layers stay TP over
  // all ranks, fed by a DP gather and left by a reduce-scatter. Unset without
  // attention DP.
  std::optional<DpAttentionLogitsContext> dp;
  // --enable-dp-lm-head: the LM head is vocab-parallel over attention TP.
  bool enable_dp_lm_head = false;
  // The attention projections' group: tp without attention DP.
  LinearParallelGroup attn_tp;
  GlmMoeDsaAttentionSettings attention;
  std::string moe_runner_backend;
  std::int64_t context_length = 0;
  // The MoE layers' dual-stream shared expert under graph capture
  // (DeepseekV2MoE.forward_normal_dual_stream).
  std::optional<c10::cuda::CUDAStream> alt_stream;
};

// The gated MLP of the dense layers and the unfused shared expert:
// gate_up_proj -> SiluAndMul -> down_proj, rank partial (the caller reduces).
class GlmMoeDsaMlp {
 public:
  GlmMoeDsaMlp(const GlmMoeDsaParameters&, const std::string& prefix, const PackageKernels&);
  [[nodiscard]] at::Tensor forward(const at::Tensor& x) const;
 private:
  const PackageKernels& kernels_;
  LinearBase& gate_up_;
  LinearBase& down_;
};

// DeepseekV2MoE.forward_normal: shared expert (or its fused slot), MoEGate
// FP32 logits, TopK and the routed experts of seam (c). Rank partial.
class GlmMoeDsaMoE {
 public:
  GlmMoeDsaMoE(GlmMoeDsaParameters&, std::int64_t layer, const GlmMoeDsaModelContext&);
  // The routed experts plus, unless local_shared(), the shared expert.
  [[nodiscard]] at::Tensor forward(const at::Tensor& x);
  // GlmMoeDsaParameters::local_shared_experts: forward() returns the routed
  // experts only and the caller adds shared() of its own rows after the MoE
  // return.
  [[nodiscard]] bool local_shared() const noexcept { return local_shared_; }
  [[nodiscard]] at::Tensor shared(const at::Tensor& x) const;
  [[nodiscard]] std::int64_t omitted_resident_bytes() const;
  // The routed experts on gathered rows with the padding rows left out:
  // `padding` is bool [rows, 1] (ForwardBatch::dp_moe_padding_rows). The
  // router materializes its top-k so those rows route nowhere.
  [[nodiscard]] bool skips_padding() const { return standard_topk_ != nullptr; }
  [[nodiscard]] at::Tensor forward_skipping(const at::Tensor& x, const at::Tensor& padding);
  // A prequantized row gather: this rank quantizes its rows and computes
  // their router logits (prequantize), the ranks gather those in place of
  // the BF16 rows (half the bytes), and forward_prequantized runs the routed
  // experts on the gathered rows as forward() would on the BF16 rows.
  // Whether the routed experts take prequantized rows (the block-FP8 and
  // ModelOpt NVFP4 TRT-LLM methods).
  [[nodiscard]] bool prequantizes() const;
  struct Prequantized { at::Tensor values, scales, logits; };
  [[nodiscard]] Prequantized prequantize(const at::Tensor& x) const;
  [[nodiscard]] at::Tensor forward_prequantized(const Prequantized& rows);
 private:
  bool local_shared_ = false;
  std::unique_ptr<TopK> standard_topk_;
  std::unique_ptr<MoEGate> gate_;
  ModelWeights gate_storage_;
  std::unique_ptr<GlmMoeDsaMlp> shared_;
  std::unique_ptr<TopK> topk_;
  std::unique_ptr<FusedMoE> experts_;
  std::optional<c10::cuda::CUDAStream> alt_stream_;
};

// DeepseekV2AttentionMLA projections around the DSA core of seam (b).
class GlmMoeDsaAttention {
 public:
  GlmMoeDsaAttention(const GlmMoeDsaParameters&, std::int64_t layer, const GlmMoeDsaModelContext&,
                     std::shared_ptr<RotaryEmbedding> rope);
  // o_proj output, rank partial (reduce_results is the decoder's).
  [[nodiscard]] at::Tensor forward(const at::Tensor& hidden, const at::Tensor& positions,
                                   ForwardBatch&, at::Tensor& topk_carry);
 private:
  const GlmMoeDsaConfig& config_;
  LinearBase& fused_qkv_a_;
  LinearBase& q_b_;
  LinearBase& o_proj_;
  std::int64_t local_heads_;
  ModelWeights norm_storage_;
  std::unique_ptr<RMSNorm> q_norm_, kv_norm_;
  std::unique_ptr<GlmMoeDsaLayerAttention> core_;
};

// DeepseekV2DecoderLayer: fused add+RMSNorm boundaries, TP all-reduce after
// attention and after the MLP.
class GlmMoeDsaDecoderLayer {
 public:
  GlmMoeDsaDecoderLayer(GlmMoeDsaParameters&, std::int64_t layer, const GlmMoeDsaModelContext&,
                        std::shared_ptr<RotaryEmbedding> rope);
  // residual is undefined before the first layer. mlp_pending: hidden holds
  // the previous layer's unreduced MLP output, to be reduced into this
  // layer's input norm (should_fuse_mlp_allreduce_with_next_layer); last:
  // this layer's MLP output is reduced here.
  void forward(const at::Tensor& positions, at::Tensor& hidden, at::Tensor& residual,
               ForwardBatch&, at::Tensor& topk_carry, bool& mlp_pending, bool last);
  [[nodiscard]] std::int64_t omitted_resident_bytes() const {
    return moe_ ? moe_->omitted_resident_bytes() : 0;
  }
 private:
  // Attention DP: local attention, then the MLP over every DP shard's rows.
  void forward_dp(const at::Tensor& positions, at::Tensor& hidden, at::Tensor& residual,
                  ForwardBatch&, at::Tensor& topk_carry);
  std::optional<DpAttentionLogitsContext> dp_;
  const PackageKernels* kernels_ = nullptr;
  std::function<at::Tensor(const at::Tensor&)> all_reduce_;
  std::function<bool(std::int64_t)> fuse_allreduce_;
  std::function<void(at::Tensor&, at::Tensor&, const at::Tensor&)> allreduce_residual_rmsnorm_;
  at::Tensor input_gamma_, post_gamma_;
  std::string name_;
  ModelWeights norm_storage_;
  std::unique_ptr<RMSNorm> input_norm_, post_norm_;
  std::unique_ptr<GlmMoeDsaAttention> attention_;
  std::unique_ptr<GlmMoeDsaMlp> mlp_;
  std::unique_ptr<GlmMoeDsaMoE> moe_;
  // Overlaps the attention-DP local shared expert with the MoE under capture.
  std::optional<c10::cuda::CUDAStream> alt_stream_;
};

// The MLA rotary table (get_rope, is_neox_style = not rope_interleave).
[[nodiscard]] std::shared_ptr<RotaryEmbedding> make_glm_moe_dsa_rope(
    const GlmMoeDsaConfig&, const at::Device&);

// DeepseekV2Model + DeepseekV2ForCausalLM (logits) for one rank. Built from
// loaded parameters; owns the modules and the per-forward top-k carry.
class GlmMoeDsaModel {
 public:
  GlmMoeDsaModel(std::shared_ptr<GlmMoeDsaParameters> loaded, GlmMoeDsaModelContext);
  // Final hidden states after model.norm: [T, hidden].
  [[nodiscard]] at::Tensor forward(ForwardBatch&);
  [[nodiscard]] at::Tensor embed_tokens(const at::Tensor& ids) const;
  [[nodiscard]] LogitsProcessorOutput logits(const at::Tensor& normalized, ForwardBatch&) const;
  // NEXTN head: logits of already-normalized rows (decode metadata).
  [[nodiscard]] at::Tensor head_logits(const at::Tensor& normalized) const;
  // The loaded LM head weight [vocabulary rows on this rank, hidden] BF16.
  [[nodiscard]] at::Tensor lm_head_weight() const;
  // The same under attention DP: the rows' DP logprob counts come from
  // `batch` (the draft forward's MLP-synchronized batch).
  [[nodiscard]] at::Tensor dp_head_logits(const at::Tensor& normalized, const ForwardBatch& batch) const;
  [[nodiscard]] bool dp_attention() const noexcept { return context_.dp.has_value(); }
  // The last layer's top-k carry (index_share_for_mtp_iteration seed).
  [[nodiscard]] const at::Tensor& topk_carry() const noexcept { return topk_carry_; }
  // model.norm output of the last forward (EAGLE's spec_info.hidden_states
  // source, as the logits processor captures it).
  [[nodiscard]] const at::Tensor& last_hidden() const noexcept { return last_hidden_; }
  [[nodiscard]] RotaryEmbedding& rope() const { return *rope_; }
  [[nodiscard]] std::int64_t omitted_resident_bytes(std::int64_t context, std::int64_t steps,
                                                     std::int64_t drafts) const;
  [[nodiscard]] const GlmMoeDsaParameters& parameters() const { return *parameters_; }
 private:
  std::shared_ptr<GlmMoeDsaParameters> parameters_;
  GlmMoeDsaModelContext context_;
  std::shared_ptr<RotaryEmbedding> rope_;
  ModelWeights norm_storage_;
  std::unique_ptr<RMSNorm> norm_;
  std::vector<std::unique_ptr<GlmMoeDsaDecoderLayer>> layers_;
  at::Tensor topk_carry_, last_hidden_;
};

// The NEXTN layer: enorm/hnorm (one fused kernel), eh_proj, one sparse decoder
// layer, shared_head.norm. The
// embedding and LM head are the target's.
class GlmMoeDsaNextN {
 public:
  GlmMoeDsaNextN(std::shared_ptr<GlmMoeDsaParameters> loaded, GlmMoeDsaModelContext,
                 const GlmMoeDsaModel& target);
  // previous_hidden: the target's (or previous draft step's) hidden rows.
  // Returns shared_head.norm(hidden) and updates the top-k carry, which a
  // caller seeds from the target when index_share_for_mtp_iteration.
  [[nodiscard]] at::Tensor forward(ForwardBatch&, const at::Tensor& previous_hidden,
                                   at::Tensor& topk_carry);
  [[nodiscard]] const GlmMoeDsaModel& target() const noexcept { return target_; }
  [[nodiscard]] std::int64_t omitted_resident_bytes() const { return decoder_->omitted_resident_bytes(); }
 private:
  std::shared_ptr<GlmMoeDsaParameters> parameters_;
  GlmMoeDsaModelContext context_;
  const GlmMoeDsaModel& target_;
  TVMFFISafeCallType fused_eh_norm_ = nullptr;
  ModelWeights norm_storage_;
  std::unique_ptr<RMSNorm> shared_head_norm_;
  std::unique_ptr<GlmMoeDsaDecoderLayer> decoder_;
};

}  // namespace qvac_grid
