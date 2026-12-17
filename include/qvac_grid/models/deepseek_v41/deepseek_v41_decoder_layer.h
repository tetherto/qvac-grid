#pragma once
#include "qvac_grid/layers/moe/expert_layout_storage.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_parameters.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_hyperconnection.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_engram.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_moe.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_boundary.h"
#include <ATen/cuda/CUDAEvent.h>
#include <functional>
#include <memory>

namespace qvac_grid {
class NcclGroup;
class CustomAllReduceV2;
// Fuses deferred MoE finalize, shared add, TP all-reduce and HC post mixing
// into one kernel that stages rows through CustomAllReduceV2's push plane.
class DeepseekV41FusedMoePost {
 public:
  // Null without a module for this geometry or a push plane that can run it;
  // the post then runs unfused.
  static std::shared_ptr<const DeepseekV41FusedMoePost> make(const PackageKernels& kernels,
      CustomAllReduceV2* comm, std::int64_t world_size, std::int64_t hidden,
      std::int64_t top_k, std::int64_t hc_mult);
  DeepseekV41FusedMoePost(CustomAllReduceV2& comm, void* kernel, std::int64_t hidden,
      std::int64_t top_k);
  // At most 384 rows, whose BF16 output fits one push slot.
  [[nodiscard]] bool can_fuse(std::int64_t rows) const;
  // Returns the post-mixed residual [T, hc, hidden].
  [[nodiscard]] at::Tensor run(const DeferredFinalizeOutput& routed, const at::Tensor& shared,
      const at::Tensor& residual, const DeepseekHcTriplet& stats) const;
  // The quant epilogue addresses one 128-row scale tile.
  [[nodiscard]] bool can_quant(std::int64_t rows) const { return quant_kernel_ && rows>0 && rows<=128; }
  // run() plus the next attention's combine, RMSNorm and MXFP8 input.
  [[nodiscard]] DeepseekHcState run_quant(const DeferredFinalizeOutput& routed, const at::Tensor& shared,
      const at::Tensor& residual, const DeepseekHcTriplet& stats, const at::Tensor& norm_weight,
      double eps) const;
  void bind_quant_kernel(void* kernel) { quant_kernel_=kernel; }
 private:
  CustomAllReduceV2* comm_;
  void* kernel_;
  void* quant_kernel_{};
  std::int64_t hidden_, top_k_;
};

// Fuses the attention's TP all-reduce, HC post mixing and the MoE input's
// combine and RMSNorm into one kernel on the same push plane.
class DeepseekV41FusedAttnPost {
 public:
  // Null without a module for this geometry or a push plane that can run it.
  static std::shared_ptr<const DeepseekV41FusedAttnPost> make(const PackageKernels& kernels,
      CustomAllReduceV2* comm, std::int64_t world_size, std::int64_t hidden,
      std::int64_t hc_mult);
  DeepseekV41FusedAttnPost(CustomAllReduceV2& comm, void* kernel, std::int64_t hidden,
      at::Tensor idx, at::Tensor weights);
  [[nodiscard]] bool can_fuse(std::int64_t rows) const;
  // Returns the post-mixed residual [T, hc, hidden] and the MoE input [T, hidden].
  [[nodiscard]] std::pair<at::Tensor, at::Tensor> run(const at::Tensor& partial,
      const at::Tensor& residual, const DeepseekHcTriplet& stats,
      const at::Tensor& norm_weight, double eps) const;
 private:
  CustomAllReduceV2* comm_;
  void* kernel_;
  std::int64_t hidden_;
  at::Tensor idx_, weights_;
};

// The attention backend owns cache/forward metadata. The layer owns the
// residual boundary; its transports come from the forward's layer call
// (attention boundary over attention TP, MoE transport, TP-only at attention
// DP 1).
class DeepseekV41DecoderLayer {
 public:
  using AllReduce = DeepseekV4LayerCall;
  using Attention = std::function<at::Tensor(const at::Tensor&)>;
  // The attention in stages (DeepseekV4AttnBackend): core and per-row
  // output projection, or per-row head (returns q_lora) and the rest. With a
  // two-batch MoE the layer projects, mixes and gathers the first child's
  // rows while the second child's are projected, and may return before the
  // second child's MoE rows are back (outgoing); the next layer then runs
  // the first child's head before it finishes them (incoming).
  struct AttentionStages {
    std::function<at::Tensor(const at::Tensor&)> core;
    std::function<at::Tensor(const at::Tensor&, std::int64_t, std::int64_t)> project;
    std::function<at::Tensor(const at::Tensor&, std::int64_t, std::int64_t)> prepare;
    std::function<at::Tensor(const at::Tensor&, const at::Tensor&)> prepared;
  };
  // Finishes the previous layer's second-child rows (residual and nothing else).
  using PendingRows = std::function<void()>;
  DeepseekV41DecoderLayer(DeepseekV41Parameters& parameters,
      const json::Value& config, const PackageKernels& kernels,
      DeepseekAotOps& ops, std::int64_t num_sms, std::int64_t layer_id,
      LinearParallelGroup tp, bool compensated_hc);
  [[nodiscard]] DeepseekHcState forward(DeepseekHcState state,
      const at::Tensor& input_ids, const at::Tensor& hash_ids,
      const Attention& attention, const AllReduce& all_reduce,
      const std::function<void(const at::Tensor&)>& capture_attention_input = {},
      ForwardMode mode = ForwardMode::EXTEND,
      const AttentionStages* stages = nullptr,
      PendingRows* incoming = nullptr, PendingRows* outgoing = nullptr) const;
  // An empty attention-DP shard: the Engram DP lookup and the MoE transport
  // still enter their collectives, matching the peers that run tokens.
  void forward_idle(const AllReduce& call) const;
  bool supports_stats_stream() const {return attention_hc_->stats_stream_policy().enabled();}
  void bind_stats_stream(c10::cuda::CUDAStream stream) {
    if(stats_stream_)throw std::logic_error("HC stats stream already bound");
    if(!supports_stats_stream())throw std::logic_error("HC backend has no stats-stream capability");
    stats_stream_=stream;
  }
  void bind_fused_moe_post(std::shared_ptr<const DeepseekV41FusedMoePost> post) {
    fused_moe_post_=std::move(post);
  }
  void bind_fused_attn_post(std::shared_ptr<const DeepseekV41FusedAttnPost> post) {
    fused_attn_post_=std::move(post);
  }
  [[nodiscard]] bool has_engram() const { return engram_projection_ != nullptr; }
  // The next layer's attention norm, for the fused MoE post.
  void bind_next_boundary(const at::Tensor& norm_weight) { next_attn_norm_=norm_weight; }
  // The next layer's attention mHC, for the fused FFN-to-attention boundary.
  void bind_next_attention(const DeepseekV4Hyperconnection* attention_hc) { next_attention_hc_=attention_hc; }
  [[nodiscard]] const DeepseekV4Hyperconnection* attention_hc() const { return attention_hc_.get(); }
  [[nodiscard]] const at::Tensor& attention_norm_weight() const { return attention_hc_->norm_weight(); }
  at::Tensor tail_source_input(const DeepseekHcState& state) const {
    if (has_engram()) throw std::invalid_argument("V4.1 late-layer source cannot carry Engram");
    return attention_hc_->combine(state);
  }
 private:
  // Local shared experts with attention DP: the MoE transport of an extend round whose local
  // rows were routed and quantized before the gather. Every rank decides from
  // the round's global state, so idle and empty shards take the same path.
  struct PrequantMoe {
    DeepseekV4MoeTransport transport;
    std::vector<at::Tensor> parts;  // the gathered quantized activation
    DeepseekV4RoutingOutput routing;
    bool mxfp8 = false;
  };
  void stage_prequant(const PrequantMoe& prequant, const at::Tensor& input) const;
 public:
  // NVFP4 prequantized gathers: agree on one MoE input scale across the
  // attention-DP ranks (collective; call for every layer before serving).
  void agree_prequant_input_scale(NcclGroup& group, std::int64_t attn_tp_size) const;
 private:
  void check_prequant_taken(const PrequantMoe& prequant) const;
  mutable bool prequant_scale_agreed_ = false;
  bool mhc_post_combine_prefill(const at::Tensor& output,const DeepseekHcTriplet& stats,bool two_batch) const;
  std::optional<PrequantMoe> prequant_moe(const AllReduce& call, const at::Tensor& local,
                                          const at::Tensor& input_ids) const;
  at::Tensor routed_forward(const at::Tensor& input, const DeepseekV4RoutingOutput& routing, bool tp) const;
  DeepseekV4ModelConfig moe_config_;
  std::unique_ptr<DeepseekV2MoE> moe_;
  bool use_tp(std::int64_t gathered_tokens, const AllReduce& call) const;
  std::unique_ptr<DeepseekV4Hyperconnection> attention_hc_, ffn_hc_;
  const PackageKernels* kernels_;
  LinearBase* engram_projection_{};
  EngramEmbedding* engram_{};
  at::Tensor engram_q_, engram_k_;
  at::Tensor vision_correction_bias_;
  std::optional<std::int64_t> image_token_id_;
  std::int64_t engram_start_{}, engram_columns_{}, hidden_{}, hc_mult_{};
  double eps_{};
  std::string dump_prefix_;
  bool dump_rank_{};
  int device_index_{-1};
  mutable at::cuda::CUDAEvent moe_input_ready_,shared_done_;
  std::optional<c10::cuda::CUDAStream> stats_stream_;
  std::shared_ptr<const DeepseekV41FusedMoePost> fused_moe_post_;
  std::shared_ptr<const DeepseekV41FusedAttnPost> fused_attn_post_;
  at::Tensor next_attn_norm_;
  const DeepseekV4Hyperconnection* next_attention_hc_{};
  mutable at::cuda::CUDAEvent stats_input_ready_,stats_done_;
  std::unique_ptr<DeepseekV2MoE> tp_moe_;
  std::int64_t tp_max_tokens_ = 0;
  std::shared_ptr<ExpertLayoutStorage> expert_storage_;
};
}  // namespace qvac_grid
