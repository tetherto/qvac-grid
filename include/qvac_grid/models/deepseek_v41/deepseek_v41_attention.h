#pragma once
#include "qvac_grid/models/deepseek_v41/deepseek_v41_parameters.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_fused_kernels.h"
#include <memory>
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attention.h"
#include "qvac_grid/layers/attention/attention_head_padding.h"
#include "qvac_grid/layers/linear/mxfp8_linear.h"
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAStream.h>
#include <functional>
#include <optional>
#include <string_view>
namespace qvac_grid {
struct DeepseekV41DraftAttentionStreamPolicy {
  std::int64_t capture_max_rows{};
  bool enabled() const { return capture_max_rows>0; }
  bool allows(std::int64_t rows,bool capture) const {
    return enabled() && capture && rows>=0 && rows<=capture_max_rows;
  }
};
DeepseekV41DraftAttentionStreamPolicy deepseek_v41_parse_draft_attention_stream_policy(
    std::string_view payload,std::string_view upstream,bool separate_qkv);
at::Tensor deepseek_v41_precompute_freqs(const DeepseekV4ModelConfig&,
    std::int64_t layer_id, const at::Device& device);
// The grouped output absorb o [T, G, D] x wo_a [G, R, D] -> [T, G, R]: an
// einsum("tgd,grd->tgr") batched GEMM, written straight into the token-major
// [T, G, R] that wo_b reads.
at::Tensor deepseek_v41_wo_a_token_major(const at::Tensor& output,
    const at::Tensor& wo_a, std::int64_t groups, std::int64_t rank);

// V4.1 MQALayer projection boundary. Cache storage, source-layer sharing and
// index selection belong to the attention backend; no query-head RMSNorm.
class DeepseekV41MqaProjections {
 public:
  DeepseekV41MqaProjections(DeepseekV41Parameters& parameters,
      const json::Value& config, DeepseekAotOps& ops, std::int64_t layer,
      LinearParallelGroup tp, at::Tensor freqs_real, bool separate_qkv = false);
  at::Tensor project_kv(const at::Tensor& input) const;
  // DSparkAttention owns independent Q and KV projections. Its backend owns
  // cache placement; both chains join before the returned query is consumed.
  [[nodiscard]] DeepseekV4MqaPrepared prepare_split(const at::Tensor& input,
      const at::Tensor& positions,const std::function<void(const at::Tensor&)>& store_kv,
      std::optional<c10::cuda::CUDAStream> kv_stream = {}) const;
  [[nodiscard]] DeepseekV4MqaPrepared prepare(const at::Tensor& input,
      const at::Tensor& positions, bool compute_kv = false,
      AttentionHeadPadding* query_padding = nullptr,
      std::int64_t parent_rows = 0, std::int64_t start = 0, bool mega = false) const;
  // prepare() in stages, so a caller can fork side streams between them:
  // wqkv_a, then Q-A (q_lora and the raw KV half), then Q-B with RoPE into the
  // padded query buffer.
  [[nodiscard]] at::Tensor project_qkv_a(const at::Tensor& input,
      const at::Tensor& positions) const;
  void compute_q_a(const at::Tensor& qkv_a, DeepseekV4MqaPrepared& result) const;
  // parent_rows/start: these rows are [start, start + rows) of a parent
  // batch whose padded query buffer the attention reads (two-batch children).
  // mega: project Q unroped in MegaAttention's fused layout (enable_mega()).
  void compute_q_b(const at::Tensor& positions, AttentionHeadPadding* query_padding,
      DeepseekV4MqaPrepared& result, std::int64_t parent_rows = 0, std::int64_t start = 0,
      bool mega = false) const;
  // SM100 MegaAttention prefill (FlashMLA fused_norm_rope_attn_rope_cast_fwd):
  // a Q-chunk-permuted wq_b copy, and wo_a as FP8 in the fused output layout
  // for DeepGEMM's FP8-out batched GEMM, which writes wo_b's MXFP8 input.
  // Whether this layer's geometry and linears can use enable_mega().
  [[nodiscard]] bool supports_mega() const;
  void enable_mega();
  [[nodiscard]] bool mega() const { return static_cast<bool>(wq_mega_); }
  [[nodiscard]] at::Tensor project_output_mega(const at::Tensor& out_fp8,
      const at::Tensor& out_sf) const;
  [[nodiscard]] const at::Tensor& freqs() const { return freqs_; }
  // QVAC_V41_MEGA_CHECK: the standard-layout roped Q for a fused Q, and the
  // MegaAttention outputs compared with the standard path's attention.
  [[nodiscard]] at::Tensor mega_standard_q(const at::Tensor& q_fused,const at::Tensor& positions) const;
  void mega_check(std::int64_t layer,const at::Tensor& out_fp8,const at::Tensor& out_sf,
      const at::Tensor& standard_attention,const at::Tensor& positions) const;
  [[nodiscard]] std::int64_t heads() const { return heads_; }
  [[nodiscard]] at::Tensor project_output(at::Tensor attention,
      const at::Tensor& positions) const;
  [[nodiscard]] const at::Tensor& kv_norm_weight() const { return kv_norm_; }
  [[nodiscard]] const at::Tensor& sink() const { return sink_; }
  [[nodiscard]] const at::Tensor& padded_sink() const { return padded_sink_; }
 private:
  DeepseekAotOps* ops_;
  // Package kernels for the Q projection's RoPE (written into the padded
  // output) and for inverse RoPE + WO-A.
  std::unique_ptr<DeepseekV41FusedKernels> fused_;
  bool fused_q_rope_{}, fused_wo_a_{};
  // Tiled Triton RoPE of the rotary tail, in place: forward for Q without
  // head padding, inverse for the WO-A input (needs run-time compile).
  bool triton_inv_rope_{};
  void rope_tail_triton(const at::Tensor& tail,const at::Tensor& positions,bool inverse) const;
  LinearBase *wqkv_{}, *wqa_{}, *wkv_{}, *wq_, *wo_;
  at::Tensor q_norm_, kv_norm_, wo_a_, sink_, padded_sink_, freqs_;
  std::unique_ptr<FlashinferMxfp8Linear> wq_mega_;
  const FlashinferMxfp8Linear* wo_mxfp8_{};
  at::Tensor wo_a_fp8_, wo_a_sfb_;
  std::int64_t heads_, dim_, rope_, groups_, rank_, hidden_;
  double eps_;
  std::string dump_prefix_;
  bool dump_rank_{};
  mutable at::cuda::CUDAEvent split_input_ready_,split_kv_done_;
};
}  // namespace qvac_grid
