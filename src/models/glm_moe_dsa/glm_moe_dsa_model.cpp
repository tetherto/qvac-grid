#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_model.h"
#include "qvac_grid/layers/dp_attention.h"
#include "qvac_grid/layers/moe/fp8_flashinfer_trtllm.h"
#include "qvac_grid/layers/moe/quant_methods.h"

#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/multimem_all_gather.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/layers/layer_boundary/ops.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"

#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>

#include <numeric>
#include <optional>
#include <stdexcept>

namespace qvac_grid {
namespace {
// Captured decode buckets (rows per attention-DP rank) whose padding rows the
// routed experts leave out. GLM-5.3 on 8xB300, DP8 + EP8, 16K prompts: 64
// users (full 32-row buckets) decode 28.79 -> 28.51 ms per step without the
// skip; 1 user (padded 4-row buckets) keeps it, 15.0 ms per step.
constexpr std::int64_t kSkipPaddingMaxRows = 16;
// A module-owned RMSNorm over a loaded weight: the shared RMSNorm owns its
// storage and kernels; the checkpoint value is copied in once.
std::unique_ptr<RMSNorm> loaded_norm(ModelWeights& storage, const GlmMoeDsaParameters& p,
    const std::string& name, const PackageKernels& kernels, const at::Device& device,
    bool with_residual) {
  const auto& value = p.tensor(name);
  auto norm = std::make_unique<RMSNorm>(storage, name, value.numel(), p.config().rms_norm_eps,
                                        kernels, device, with_residual);
  storage.parameters.at(name)->data.copy_(value);
  return norm;
}

// The SUM_LEN MoE return when every attention-DP shard is one whole expert
// rank (attn_dp = moe_ep = TP, attention TP 1): a large extend's reduce-scatter
// with per-shard sizes replaces the all-reduce + dp_scatter (the gather's
// all_gatherv layout). Empty where it does not apply; never under capture.
std::optional<at::Tensor> reduce_scatter_expert_rows(const at::Tensor& output, const ForwardBatch& batch,
    const DpAttentionConfig& config, NcclGroup& tp, std::int64_t rows) {
  const auto world = tp.world_size();
  const auto& sizes = batch.global_num_tokens_cpu;
  if (world <= 1 || config.topology.attn_tp_size() != 1 || config.topology.attn_dp_size() != world ||
      config.topology.moe_ep_size() != world || !batch.is_extend_in_batch || get_is_capture_mode() ||
      batch.dp_padding_mode != DpPaddingMode::SUM_LEN || !sizes ||
      static_cast<std::int64_t>(sizes->size()) != world || !output.is_contiguous() ||
      std::accumulate(sizes->begin(), sizes->end(), std::int64_t{0}) != output.size(0) ||
      output.nbytes() <= static_cast<std::size_t>(tp.size_invariant_all_reduce_bytes()))
    return std::nullopt;
  const auto count = sizes->at(tp.rank());
  if (count < rows) return std::nullopt;
  auto local = at::empty({count, output.size(1)}, output.options());
  tp.reduce_scatterv(local, output, *sizes);
  return count == rows ? local : local.narrow(0, 0, rows);
}
}  // namespace

std::shared_ptr<RotaryEmbedding> make_glm_moe_dsa_rope(const GlmMoeDsaConfig& c,
                                                      const at::Device& device) {
  RotaryEmbeddingOptions options;
  options.head_size = c.qk_rope_head_dim;
  options.rotary_dim = c.qk_rope_head_dim;
  options.max_position = c.max_position_embeddings;
  options.base = c.rope_theta;
  options.is_neox_style = !c.rope_interleave;
  options.device = device;
  return get_rope(options);
}

// ---- MLP -------------------------------------------------------------------
GlmMoeDsaMlp::GlmMoeDsaMlp(const GlmMoeDsaParameters& p, const std::string& prefix,
                           const PackageKernels& kernels)
    : kernels_(kernels), gate_up_(p.linear(prefix + ".gate_up_proj")),
      down_(p.linear(prefix + ".down_proj")) {}

at::Tensor GlmMoeDsaMlp::forward(const at::Tensor& x) const {
  auto gate_up = gate_up_.forward(x);
  // SiluAndMul (activation_bf16_t_true).
  auto activated = at::empty({gate_up.size(0), gate_up.size(1) / 2}, gate_up.options());
  if (gate_up.size(0))
    tvm_ffi_call(kernels_.tvm_function("activation_bf16_t_true", "run_activation"),
                 gate_up.device(), gate_up, activated, std::string("silu"));
  return down_.forward(activated);
}

// ---- MoE -------------------------------------------------------------------
GlmMoeDsaMoE::GlmMoeDsaMoE(GlmMoeDsaParameters& p, std::int64_t layer,
                           const GlmMoeDsaModelContext& context)
    : local_shared_(p.local_shared_experts()) {
  const auto& c = p.config();
  const auto prefix = p.layer_prefix(layer) + ".mlp";
  auto& kernels = *context.kernels;
  gate_ = std::make_unique<MoEGate>(gate_storage_, prefix + ".gate", c.hidden_size,
                                    c.n_routed_experts, at::kBFloat16, context.device, kernels);
  gate_->weight.copy_(p.tensor(prefix + ".gate.weight"));
  gate_->e_score_correction_bias.copy_(p.tensor(prefix + ".gate.e_score_correction_bias"));
  const auto fused = p.options().num_fused_shared_experts;
  if (c.n_shared_experts && !fused)
    shared_ = std::make_unique<GlmMoeDsaMlp>(p, prefix + ".shared_experts", kernels);

  GlmMoeDsaMoeSpec spec;
  spec.layer_id = layer;
  spec.is_nextn = p.options().nextn;
  spec.tp_rank = context.tp.rank_in_group;
  spec.tp_size = context.tp.world_size;
  spec.ep_size = p.options().ep_size;
  spec.hidden_size = c.hidden_size;
  spec.moe_intermediate_size = c.moe_intermediate_size;
  spec.n_routed_experts = c.n_routed_experts;
  spec.num_fused_shared_experts = fused;
  spec.top_k = c.num_experts_per_tok;
  spec.n_group = c.n_group;
  spec.topk_group = c.topk_group;
  spec.renormalize = c.norm_topk_prob;
  spec.routed_scaling_factor = c.routed_scaling_factor;
  spec.weight_block_size = c.weight_block_size;
  spec.moe_runner_backend = context.moe_runner_backend;
  // TopK of DeepseekV2MoE (noaux_tc sigmoid, grouped, correction bias); the
  // experts' quant method selects the output format and scaling placement.
  TopKConfig routing;
  routing.top_k = c.num_experts_per_tok + fused;
  routing.scoring_func = "sigmoid";
  routing.use_grouped_topk = true;
  routing.num_expert_group = c.n_group;
  routing.topk_group = c.topk_group;
  routing.renormalize = c.norm_topk_prob;
  routing.shared_experts.num_fused_shared_experts = fused;
  routing.correction_bias = gate_->e_score_correction_bias;
  routing.routed_scaling_factor = c.routed_scaling_factor;
  GlmMoeDsaExpertWeights weights;
  spec.nvfp4 = c.nvfp4_experts && !p.options().nextn;
  spec.bf16_experts = c.nvfp4_experts && p.options().nextn;
  spec.quant_config = &p.quant_config();
  weights.w13_weight = p.take(prefix + ".experts.w13_weight");
  weights.w2_weight = p.take(prefix + ".experts.w2_weight");
  if (spec.nvfp4) {
    weights.w13_weight_scale_inv = p.take(prefix + ".experts.w13_weight_scale");
    weights.w2_weight_scale_inv = p.take(prefix + ".experts.w2_weight_scale");
    weights.w13_weight_scale_2 = p.take(prefix + ".experts.w13_weight_scale_2");
    weights.w2_weight_scale_2 = p.take(prefix + ".experts.w2_weight_scale_2");
    weights.w13_input_scale = p.take(prefix + ".experts.w13_input_scale");
    weights.w2_input_scale = p.take(prefix + ".experts.w2_input_scale");
  } else if (!spec.bf16_experts) {
    weights.w13_weight_scale_inv = p.take(prefix + ".experts.w13_weight_scale_inv");
    weights.w2_weight_scale_inv = p.take(prefix + ".experts.w2_weight_scale_inv");
  }
  experts_ = make_glm_moe_dsa_experts(spec, std::move(weights), routing, kernels, context.tuning,
                                      context.device);
  if (!experts_) throw std::logic_error("GlmMoeDsa seam (c) returned no experts");
  alt_stream_ = context.alt_stream;
  routing.output_format = experts_->topk_output_format();
  topk_ = std::make_unique<TopK>(routing, kernels, context.device);
  // Attention DP with local shared experts leaves the padding rows of a
  // captured MAX_LEN gather out of the routed experts (forward_skipping), so
  // it materializes the top-k ids and weights the fused router computes
  // inside the kernel.
  if (context.dp && local_shared_ && dynamic_cast<Fp8BlockFlashinferTrtllmMoEMethod*>(&experts_->quant_method())) {
    auto standard = routing;
    standard.output_format = TopKOutputFormat::Standard;
    // Precomputed routing carries the scaling the fused router applies.
    standard.apply_routed_scaling_factor_on_output = true;
    standard_topk_ = std::make_unique<TopK>(standard, kernels, context.device);
  }
}

bool GlmMoeDsaMoE::prequantizes() const {
  auto* method = &experts_->quant_method();
  return dynamic_cast<Fp8BlockFlashinferTrtllmMoEMethod*>(method) != nullptr ||
         dynamic_cast<ModelOptNvFp4TrtllmMoEMethod*>(method) != nullptr;
}

GlmMoeDsaMoE::Prequantized GlmMoeDsaMoE::prequantize(const at::Tensor& x) const {
  auto* method = &experts_->quant_method();
  if (auto* fp8 = dynamic_cast<Fp8BlockFlashinferTrtllmMoEMethod*>(method)) {
    auto [values, scales] = fp8->quantize_rows(x);
    return {values, scales, gate_->forward(x)};
  }
  // NVFP4: packed e2m1 values and their linear FP8 scales, quantized with the
  // layer's one input scale (the maximum over every expert, the same on every
  // rank), so each row quantizes as it would after the gather.
  auto parts = dynamic_cast<ModelOptNvFp4TrtllmMoEMethod&>(*method).prequantize_rows(x);
  if (parts.size() != 2) throw std::logic_error("GlmMoeDsa NVFP4 prequantized rows need values and scales");
  return {parts[0], parts[1], gate_->forward(x)};
}

at::Tensor GlmMoeDsaMoE::forward_prequantized(const Prequantized& rows) {
  auto* method = &experts_->quant_method();
  if (auto* fp8 = dynamic_cast<Fp8BlockFlashinferTrtllmMoEMethod*>(method))
    return fp8->run_prequantized(*experts_, rows.values, rows.scales, rows.logits, topk_->config());
  // NVFP4: the method takes staged rows for the placeholder input they stand
  // for (prequantized_moe_rows), routing from the gathered logits in-kernel.
  const auto total = rows.values.size(0);
  const auto placeholder = at::empty({total, rows.values.size(1) * 2},
                                     rows.logits.options().dtype(at::kBFloat16));
  prequantized_moe_rows() = {placeholder.data_ptr(), total, {rows.values, rows.scales}};
  auto output = experts_->forward(placeholder, topk_->forward_output(placeholder, rows.logits));
  if (prequantized_moe_rows().input != nullptr) {
    prequantized_moe_rows() = {};
    throw std::logic_error("GlmMoeDsa NVFP4 prequantized gather: the experts did not take the gathered rows");
  }
  return output;
}

at::Tensor GlmMoeDsaMoE::forward_skipping(const at::Tensor& x, const at::Tensor& padding) {
  if (!standard_topk_) throw std::logic_error("GlmMoeDsa MoE: the materialized routing is not built");
  auto& method = dynamic_cast<Fp8BlockFlashinferTrtllmMoEMethod&>(experts_->quant_method());
  auto routed = standard_topk_->forward(x, gate_->forward(x));
  routed.topk_ids.masked_fill_(padding, -1);
  // BF16 weights, as the fused router hands them to its finalize.
  return method.run_routed_rows(*experts_, x, routed.topk_ids, routed.topk_weights.to(at::kBFloat16));
}

at::Tensor GlmMoeDsaMoE::shared(const at::Tensor& x) const {
  if (!local_shared_ || !shared_)
    throw std::logic_error("GlmMoeDsa MoE: shared() is for local shared experts");
  return shared_->forward(x);
}

at::Tensor GlmMoeDsaMoE::forward(const at::Tensor& x) {
  if (local_shared_) return experts_->forward(x, topk_->forward_output(x, gate_->forward(x)));
  if (alt_stream_ && shared_ && x.size(0) > 0 && get_is_capture_mode() &&
      !BreakableCudaGraph::active()) {
    // forward_normal_dual_stream: router and routed experts on the main
    // stream, the shared expert on the alt stream, joined before the sum.
    const auto current = c10::cuda::getCurrentCUDAStream(x.device().index());
    at::cuda::CUDAEvent fork;
    fork.record(current);
    fork.block(*alt_stream_);
    auto routed = experts_->forward(x, topk_->forward_output(x, gate_->forward(x)));
    at::Tensor shared;
    {
      c10::cuda::CUDAStreamGuard guard(*alt_stream_);
      shared = shared_->forward(x);
    }
    at::cuda::CUDAEvent join;
    join.record(*alt_stream_);
    join.block(current);
    return routed + shared;
  }
  // forward_normal: shared expert first, then router and routed experts;
  // the decoder reduces the rank-local sum once.
  auto shared = shared_ && x.size(0) ? shared_->forward(x) : at::Tensor();
  auto routed = experts_->forward(x, topk_->forward_output(x, gate_->forward(x)));
  return shared.defined() ? routed + shared : routed;
}

std::int64_t GlmMoeDsaMoE::omitted_resident_bytes() const {
  return experts_->omitted_resident_bytes();
}

// ---- Attention -------------------------------------------------------------
GlmMoeDsaAttention::GlmMoeDsaAttention(const GlmMoeDsaParameters& p, std::int64_t layer,
    const GlmMoeDsaModelContext& context, std::shared_ptr<RotaryEmbedding> rope)
    : config_(p.config()),
      fused_qkv_a_(p.linear(p.layer_prefix(layer) + ".self_attn.fused_qkv_a_proj_with_mqa")),
      q_b_(p.linear(p.layer_prefix(layer) + ".self_attn.q_b_proj")),
      o_proj_(p.linear(p.layer_prefix(layer) + ".self_attn.o_proj")),
      local_heads_(p.config().num_attention_heads / context.attn_tp.world_size) {
  const auto attn = p.layer_prefix(layer) + ".self_attn";
  const auto& kernels = *context.kernels;
  q_norm_ = loaded_norm(norm_storage_, p, attn + ".q_a_layernorm.weight", kernels, context.device, false);
  kv_norm_ = loaded_norm(norm_storage_, p, attn + ".kv_a_layernorm.weight", kernels, context.device, false);
  GlmMoeDsaLayerSpec spec;
  spec.layer_id = p.options().nextn ? 0 : layer;
  spec.is_nextn = p.options().nextn;
  // DeepseekV2AttentionMLA: NEXTN always "skips" and lets the next skip.
  spec.skip_topk = spec.is_nextn || config_.skips_topk(layer);
  spec.next_skip_topk = spec.is_nextn ||
      (layer + 1 < config_.num_hidden_layers && config_.skips_topk(layer + 1));
  GlmMoeDsaMlaWeights weights{&p.w_kc(layer), &p.w_vc(layer), &p.linear(attn + ".kv_b_proj")};
  std::optional<GlmMoeDsaIndexerWeights> indexer;
  if (p.owns_indexer(layer))
    indexer = GlmMoeDsaIndexerWeights{&p.linear(attn + ".indexer.wq_b"),
                                      &p.linear(attn + ".indexer.wk_weights_proj"),
                                      &p.tensor(attn + ".indexer.k_norm.weight"),
                                      &p.tensor(attn + ".indexer.k_norm.bias")};
  core_ = make_glm_moe_dsa_layer_attention(context.attention, spec, weights, indexer,
                                           std::move(rope), kernels);
  if (!core_) throw std::logic_error("GlmMoeDsa seam (b) returned no layer attention");
}

at::Tensor GlmMoeDsaAttention::forward(const at::Tensor& hidden, const at::Tensor& positions,
                                       ForwardBatch& batch, at::Tensor& topk_carry) {
  // DeepseekV2AttentionMLA: an empty attention-DP shard (and an idle shard's
  // padding rows) runs no projection, indexer or attention metadata; the
  // decoder's DP gather still joins its peers.
  if (hidden.size(0) == 0 || is_idle(batch.forward_mode)) return hidden;
  const auto& c = config_;
  auto latent = fused_qkv_a_.forward(hidden);
  GlmMoeDsaMlaInputs in;
  in.hidden = hidden;
  in.positions = positions;
  in.q_lora = q_norm_->forward(latent.narrow(-1, 0, c.q_lora_rank));
  in.kv_c = kv_norm_->forward(latent.narrow(-1, c.q_lora_rank, c.kv_lora_rank));
  in.k_pe = latent.narrow(-1, c.q_lora_rank + c.kv_lora_rank, c.qk_rope_head_dim);
  in.q = q_b_.forward(in.q_lora).view({-1, local_heads_, c.qk_head_dim()});
  auto output = core_->forward(in, batch, topk_carry);
  return o_proj_.forward(output);
}

// ---- Decoder layer ---------------------------------------------------------
GlmMoeDsaDecoderLayer::GlmMoeDsaDecoderLayer(GlmMoeDsaParameters& p, std::int64_t layer,
    const GlmMoeDsaModelContext& context, std::shared_ptr<RotaryEmbedding> rope)
    : dp_(context.dp), kernels_(context.kernels.get()),
      all_reduce_(context.all_reduce), fuse_allreduce_(context.fuse_allreduce),
      allreduce_residual_rmsnorm_(context.allreduce_residual_rmsnorm), name_(p.layer_prefix(layer)) {
  if (!all_reduce_) throw std::invalid_argument("GlmMoeDsa decoder layer needs a TP all-reduce");
  const auto prefix = p.layer_prefix(layer);
  const auto& kernels = *context.kernels;
  input_norm_ = loaded_norm(norm_storage_, p, prefix + ".input_layernorm.weight", kernels, context.device, true);
  post_norm_ = loaded_norm(norm_storage_, p, prefix + ".post_attention_layernorm.weight", kernels, context.device, true);
  input_gamma_ = norm_storage_.parameters.at(prefix + ".input_layernorm.weight")->data;
  post_gamma_ = norm_storage_.parameters.at(prefix + ".post_attention_layernorm.weight")->data;
  attention_ = std::make_unique<GlmMoeDsaAttention>(p, layer, context, std::move(rope));
  if (p.config().is_sparse_layer(layer)) moe_ = std::make_unique<GlmMoeDsaMoE>(p, layer, context);
  else mlp_ = std::make_unique<GlmMoeDsaMlp>(p, prefix + ".mlp", kernels);
  alt_stream_ = context.alt_stream;
  // Local shared experts add their output after the attention-DP MoE return;
  // the TP path's all-reduce would sum every rank's full shared output.
  if (moe_ && moe_->local_shared() && !dp_)
    throw std::logic_error("GlmMoeDsa local shared experts need the attention-DP decoder path");
}

void GlmMoeDsaDecoderLayer::forward(const at::Tensor& positions, at::Tensor& hidden,
                                    at::Tensor& residual, ForwardBatch& batch, at::Tensor& carry,
                                    bool& mlp_pending, bool last) {
  if (dp_) {
    if (mlp_pending) throw std::logic_error("GlmMoeDsa attention DP has no fused MLP all-reduce");
    forward_dp(positions, hidden, residual, batch, carry);
    return;
  }
  // Debug dumps of the decoder boundaries: input_layernorm and
  // post_attention_layernorm (output, residual).
  const bool dump = debug_tensor_dump_enabled();
  const bool fuse = fuse_allreduce_ && fuse_allreduce_(hidden.size(0));
  if (mlp_pending) {
    // prepare_attn: the previous MLP all-reduce fused into this input norm.
    allreduce_residual_rmsnorm_(hidden, residual, input_gamma_);
    mlp_pending = false;
    if (dump) {
      debug_tensor_dump(name_ + ".input_layernorm.0", hidden);
      debug_tensor_dump(name_ + ".input_layernorm.1", residual);
    }
  } else if (!residual.defined()) {
    residual = hidden;
    hidden = input_norm_->forward(hidden);
    if (dump) debug_tensor_dump(name_ + ".input_layernorm", hidden);
  } else {
    input_norm_->forward_residual(hidden, residual);
    if (dump) {
      debug_tensor_dump(name_ + ".input_layernorm.0", hidden);
      debug_tensor_dump(name_ + ".input_layernorm.1", residual);
    }
  }
  hidden = attention_->forward(hidden, positions, batch, carry);
  if (fuse) {
    // prepare_mlp: the attention all-reduce fused into the post norm.
    allreduce_residual_rmsnorm_(hidden, residual, post_gamma_);
  } else {
    hidden = all_reduce_(hidden);
    if (dump) debug_tensor_dump(name_ + ".self_attn", hidden);
    post_norm_->forward_residual(hidden, residual);
  }
  if (dump) {
    debug_tensor_dump(name_ + ".post_attention_layernorm.0", hidden);
    debug_tensor_dump(name_ + ".post_attention_layernorm.1", residual);
  }
  hidden = moe_ ? moe_->forward(hidden) : mlp_->forward(hidden);
  if (fuse && !last) {
    mlp_pending = true;
    return;
  }
  hidden = all_reduce_(hidden);
  if (dump) debug_tensor_dump(name_ + ".mlp", hidden);
}

void GlmMoeDsaDecoderLayer::forward_dp(const at::Tensor& positions, at::Tensor& hidden,
                                       at::Tensor& residual, ForwardBatch& batch, at::Tensor& carry) {
  // LayerCommunicator with attention DP (attn_dp_size > 1): prepare_attn on
  // the shard's rows, then _gather_hidden_states_and_residual before the
  // MLP/MoE and _scatter_hidden_states after it. Rows are the
  // MLP-synchronized (padded) local rows; the global buffer holds every
  // shard's (ForwardBatch::global_dp_buffer_len).
  const auto& dp = *dp_;
  const auto& config = dp.config;
  auto& tp = *dp.tp_group;
  auto& attn_tp = *dp.attn_tp_group;
  if (!batch.dp_padding_mode || !batch.global_num_tokens_gpu.defined())
    throw std::logic_error("GlmMoeDsa attention DP forward needs MLP-synchronized batch counts");
  const auto rows = hidden.size(0);
  if (!residual.defined()) {
    residual = hidden;
    if (rows) hidden = input_norm_->forward(hidden);
  } else if (rows) {
    input_norm_->forward_residual(hidden, residual);
  }
  hidden = attention_->forward(hidden, positions, batch, carry);
  at::Tensor global, shared, prequantized_output, padding;
  std::optional<at::cuda::CUDAEvent> shared_done;
  const auto join_shared = [&] {
    if (!shared_done) return;
    const auto current = c10::cuda::getCurrentCUDAStream(hidden.device().index());
    shared_done->block(current);
    c10::cuda::CUDACachingAllocator::recordStream(shared.storage().data_ptr(), current);
  };
  const bool local_shared = moe_ && moe_->local_shared();
  const auto world = tp.world_size();
  if (local_shared && config.topology.attn_tp_size() != 1)
    throw std::logic_error("GlmMoeDsa local shared experts require attention TP 1");
  if (config.topology.attn_tp_size() == 1) {
    // Layernorm on the local rows before the gather (attention TP 1): the
    // fused add + RMSNorm, as the TP path's post-attention norm. Equal
    // MAX_LEN slots ride the worker's DpRowTransport (a view of its buffer,
    // consumed by this layer's MLP), a large extend SUM_LEN gather is an
    // all_gatherv; both move the same rows as dp_gather_partial.
    if (rows) post_norm_->forward_residual(hidden, residual);
    // The shared expert on this rank's rows. Under graph capture it runs on
    // the alt stream beside the gather, router and routed experts (as
    // forward_normal_dual_stream runs it beside the routed experts) and joins
    // before its sum; otherwise before the rows join the gather.
    if (local_shared && rows && alt_stream_ && get_is_capture_mode() && !BreakableCudaGraph::active()) {
      const auto current = c10::cuda::getCurrentCUDAStream(hidden.device().index());
      at::cuda::CUDAEvent fork;
      fork.record(current);
      fork.block(*alt_stream_);
      c10::cuda::CUDAStreamGuard guard(*alt_stream_);
      shared = moe_->shared(hidden);
      shared_done.emplace();
      shared_done->record(*alt_stream_);
    } else if (local_shared && rows) {
      shared = moe_->shared(hidden);
    }
    // A large SUM_LEN extend gathers its rows quantized (FP8 or packed NVFP4
    // values, their scales and the router logits: about half, or for NVFP4 a
    // third, of the BF16 bytes); the routed
    // experts take them as they would quantize the gathered BF16 rows.
    const auto& sizes = batch.global_num_tokens_cpu;
    if (local_shared && moe_->prequantizes() && batch.is_extend_in_batch && !get_is_capture_mode() &&
        *batch.dp_padding_mode == DpPaddingMode::SUM_LEN && sizes &&
        static_cast<std::int64_t>(sizes->size()) == world &&
        std::accumulate(sizes->begin(), sizes->end(), std::int64_t{0}) == batch.global_dp_buffer_len &&
        batch.global_dp_buffer_len > 0 &&
        batch.global_dp_buffer_len * hidden.size(1) * hidden.element_size() > tp.size_invariant_all_reduce_bytes()) {
      const auto count = sizes->at(tp.rank());
      const auto shard = hidden.size(0) >= count ? hidden.narrow(0, 0, count).contiguous()
                                                : at::constant_pad_nd(hidden, {0, 0, 0, count - hidden.size(0)});
      const auto mine = moe_->prequantize(shard);
      const auto total = batch.global_dp_buffer_len;
      const auto gather = [&](const at::Tensor& part) {
        auto all = at::empty({total, part.size(1)}, part.options());
        tp.all_gatherv(all, part, *sizes);
        return all;
      };
      // Byte views: FP8 or packed NVFP4 values, FP32 or FP8 scales.
      const auto gather_bytes = [&](const at::Tensor& part) {
        return gather(part.contiguous().view(at::kByte)).view(part.scalar_type());
      };
      GlmMoeDsaMoE::Prequantized all;
      all.values = gather_bytes(mine.values);
      all.scales = gather_bytes(mine.scales);
      all.logits = gather(mine.logits.contiguous());
      prequantized_output = moe_->forward_prequantized(all).contiguous();
    } else {
      global = layer_boundary::dp_gather_input(hidden.contiguous(), batch,
          layer_boundary::RowContext{config, tp, attn_tp, kernels_, rows, dp.row_transport.get()}, true);
      // Captured decode-sized steps: every rank replays the same bucket, so a
      // shard below its peers (or idle) carries padding rows. Their live flags
      // are gathered once per forward and the routed experts skip them, in
      // buckets up to kSkipPaddingMaxRows rows per rank: larger buckets are
      // full at the loads that reach them, where the materialized routing
      // only adds a launch.
      if (local_shared && moe_->skips_padding() && get_is_capture_mode() && rows > 0 &&
          rows <= kSkipPaddingMaxRows &&
          *batch.dp_padding_mode == DpPaddingMode::MAX_LEN && !batch.is_extend_in_batch &&
          batch.global_dp_buffer_len == rows * world) {
        if (!batch.dp_moe_padding_rows.defined()) {
          auto live = dp_uniform_live_rows(batch);
          if (!live.defined() || live.size(0) != rows)
            live = at::ones({rows, 1}, hidden.options().dtype(at::kLong));
          live = live.contiguous();
          auto gathered = at::empty({batch.global_dp_buffer_len, 1}, live.options());
          dp_gather_replicate(gathered, live, batch, config, tp, attn_tp, kernels_);
          batch.dp_moe_padding_rows = gathered.eq(0);
        }
        padding = batch.dp_moe_padding_rows;
      }
    }
  } else {
    global = at::empty({batch.global_dp_buffer_len, hidden.size(1)}, hidden.options());
    // Attention-TP partial sums: attention-TP rank 0 adds the residual, the
    // gather reduces them, and the residual is the gathered sum's local rows.
    auto local = config.topology.attn_tp_rank(config.tp_rank) == 0 && rows
        ? (hidden + residual).contiguous() : hidden.contiguous();
    dp_gather_partial(global, local, batch, config, tp, attn_tp, kernels_);
    residual = at::empty({rows, global.size(1)}, global.options());
    dp_scatter(residual, global, batch, config, kernels_);
    if (global.size(0)) global = post_norm_->forward(global);
  }
  if (!prequantized_output.defined() && global.size(0) == 0) {
    join_shared();
    hidden = at::zeros({rows, global.size(1)}, global.options());
    return;
  }
  auto output = prequantized_output.defined() ? prequantized_output
      : padding.defined() ? moe_->forward_skipping(global, padding).contiguous()
      : (moe_ ? moe_->forward(global) : mlp_->forward(global)).contiguous();
  auto local = at::empty({rows, output.size(1)}, output.options());
  if (*batch.dp_padding_mode == DpPaddingMode::MAX_LEN) {
    // The MLP's TP all-reduce is replaced by a reduce-scatter into each
    // shard's equal (padded) row block: the row transport's multicast
    // 2shot_pull reduce-scatter where it holds the rows (as the gather above
    // and GLM-5.3-Flash's boundary), else the NCCL reduce-scatter.
    local = layer_boundary::dp_reduce_scatter_return(output, batch,
        layer_boundary::RowContext{config, tp, attn_tp, kernels_, rows, dp.row_transport.get()});
  } else if (auto owned = reduce_scatter_expert_rows(output, batch, config, tp, rows)) {
    // Each shard is a whole expert rank (DP = EP = TP): its rows of the sum
    // with per-shard sizes, as DeepSeek V4's MoE return under EP.
    local = std::move(*owned);
  } else {
    output = all_reduce_(output);
    if (rows) dp_scatter(local, output, batch, config, kernels_);
  }
  join_shared();
  if (shared.defined()) local.add_(shared);
  hidden = local;
}

// ---- Target model ----------------------------------------------------------
GlmMoeDsaModel::GlmMoeDsaModel(std::shared_ptr<GlmMoeDsaParameters> loaded,
                               GlmMoeDsaModelContext context)
    : parameters_(std::move(loaded)), context_(std::move(context)) {
  if (!parameters_ || parameters_->options().nextn || !context_.kernels)
    throw std::invalid_argument("GlmMoeDsa model needs loaded target parameters and kernels");
  const auto& c = parameters_->config();
  rope_ = make_glm_moe_dsa_rope(c, context_.device);
  norm_ = loaded_norm(norm_storage_, *parameters_, "model.norm.weight", *context_.kernels,
                      context_.device, true);
  for (const auto layer : parameters_->layer_ids())
    layers_.push_back(std::make_unique<GlmMoeDsaDecoderLayer>(*parameters_, layer, context_, rope_));
}

at::Tensor GlmMoeDsaModel::embed_tokens(const at::Tensor& ids) const {
  // VocabParallelEmbedding returns this rank's shard of the lookup; under
  // attention DP the vocabulary is sharded over attention TP.
  auto shard = parameters_->linear("model.embed_tokens").forward(ids);
  if (!context_.dp) return context_.all_reduce(shard);
  if (context_.dp->attn_tp_group->world_size() == 1) return shard;
  std::vector<at::Tensor> values{shard};
  context_.dp->attn_tp_group->all_reduce_sum(values);
  return values.front();
}

at::Tensor GlmMoeDsaModel::forward(ForwardBatch& batch) {
  auto hidden = batch.input_embeds.defined() ? batch.input_embeds : embed_tokens(batch.input_ids);
  at::Tensor residual;
  topk_carry_ = at::Tensor();
  batch.dp_moe_padding_rows = at::Tensor();
  bool pending = false;
  for (std::size_t i = 0; i < layers_.size(); ++i)
    layers_[i]->forward(batch.positions, hidden, residual, batch, topk_carry_, pending,
                        i + 1 == layers_.size());
  if (!residual.defined()) throw std::logic_error("GlmMoeDsa model has no layers");
  // An attention-DP shard without rows skips the final norm.
  if (hidden.size(0)) norm_->forward_residual(hidden, residual);
  if (debug_tensor_dump_enabled()) debug_tensor_dump("model.norm", hidden);
  // DeepseekV2ForCausalLM hands these normalized rows to the logits
  // processor, whose captured hidden_states seed the NEXTN draft.
  last_hidden_ = hidden;
  return hidden;
}

LogitsProcessorOutput GlmMoeDsaModel::logits(const at::Tensor& normalized, ForwardBatch& batch) const {
  LogitsProcessor processor({parameters_->config().vocab_size, {}, {}, context_.dp.has_value(), false,
                             false, context_.enable_dp_lm_head},
                            context_.kernels.get(), 2048, context_.dp);
  LogitsProcessor::Gather gather;
  if (context_.group && context_.tp.world_size > 1)
    gather = [this](const std::vector<at::Tensor>& shards) {
      return context_.gatherer ? (*context_.gatherer)(shards.front())
                               : context_.group->all_gather(shards);
    };
  const auto& head = dynamic_cast<const ParallelLMHead&>(parameters_->linear("lm_head"));
  return processor.forward(normalized, LogitsMetadata::from_forward_batch(batch),
                           {[&head](const at::Tensor& x) { return head.logits(x); }}, gather);
}

at::Tensor GlmMoeDsaModel::lm_head_weight() const {
  return parameters_->linear("lm_head").param("weight").data;
}

at::Tensor GlmMoeDsaModel::head_logits(const at::Tensor& normalized) const {
  ForwardBatch batch;
  batch.forward_mode = ForwardMode::DECODE;
  batch.batch_size = normalized.size(0);
  return logits(normalized, batch).next_token_logits;
}

at::Tensor GlmMoeDsaModel::dp_head_logits(const at::Tensor& normalized, const ForwardBatch& batch) const {
  if (!context_.dp) throw std::logic_error("GlmMoeDsa DP head without attention DP");
  // The draft already selected its rows; their DP logprob counts are the
  // synchronized batch's.
  ForwardBatch head;
  head.forward_mode = ForwardMode::DECODE;
  head.batch_size = normalized.size(0);
  head.global_num_tokens_for_logprob_cpu = batch.global_num_tokens_for_logprob_cpu;
  head.global_num_tokens_for_logprob_gpu = batch.global_num_tokens_for_logprob_gpu;
  head.global_dp_buffer_len = batch.global_dp_buffer_len;
  return logits(normalized, head).next_token_logits;
}

std::int64_t GlmMoeDsaModel::omitted_resident_bytes(std::int64_t context, std::int64_t steps,
                                                     std::int64_t drafts) const {
  auto bytes = rope_->omitted_resident_bytes(context, steps, drafts);
  for (const auto& layer : layers_) bytes += layer->omitted_resident_bytes();
  return bytes;
}

// ---- NEXTN -----------------------------------------------------------------
GlmMoeDsaNextN::GlmMoeDsaNextN(std::shared_ptr<GlmMoeDsaParameters> loaded,
                               GlmMoeDsaModelContext context, const GlmMoeDsaModel& target)
    : parameters_(std::move(loaded)), context_(std::move(context)), target_(target) {
  if (!parameters_ || !parameters_->options().nextn || !context_.kernels)
    throw std::invalid_argument("GlmMoeDsa NEXTN needs loaded NEXTN parameters and kernels");
  const auto& c = parameters_->config();
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                        context_.device.index()));
  // _jit_fused_eh_norm_module's specialization; its absence is a package
  // error, never a replacement normalization.
  fused_eh_norm_ = context_.kernels->tvm_function("sgl_kernel_jit_fused_eh_norm_" +
      std::to_string(c.hidden_size) + "_" + (major >= 9 ? "true" : "false") + "_bf16_t",
      "fused_eh_norm");
  shared_head_norm_ = loaded_norm(norm_storage_, *parameters_, "model.shared_head.norm.weight",
                                  *context_.kernels, context_.device, true);
  decoder_ = std::make_unique<GlmMoeDsaDecoderLayer>(*parameters_, c.nextn_layer_id(), context_,
                                                     make_glm_moe_dsa_rope(c, context_.device));
}

at::Tensor GlmMoeDsaNextN::forward(ForwardBatch& batch, const at::Tensor& previous,
                                   at::Tensor& topk_carry) {
  const auto& c = parameters_->config();
  auto embedding = target_.embed_tokens(batch.input_ids);
  if (embedding.sizes() != previous.sizes() || !previous.is_contiguous() ||
      previous.scalar_type() != at::kBFloat16)
    throw std::invalid_argument("GlmMoeDsa NEXTN needs contiguous BF16 target hidden rows");
  auto fused = at::empty({embedding.size(0), 2 * c.hidden_size}, embedding.options());
  if (embedding.size(0))
    tvm_ffi_call(fused_eh_norm_, embedding.device(), embedding, previous,
                 parameters_->tensor("model.enorm.weight"), parameters_->tensor("model.hnorm.weight"),
                 fused, c.rms_norm_eps);
  // eh_proj: an unquantized nn.Linear (F.linear).
  auto hidden = embedding.size(0)
      ? batch_invariant::linear(fused, parameters_->linear("model.eh_proj").param("weight").data,
                                context_.kernels.get())
      : at::empty({0, c.hidden_size}, embedding.options());
  at::Tensor residual;
  bool pending = false;
  batch.dp_moe_padding_rows = at::Tensor();
  decoder_->forward(batch.positions, hidden, residual, batch, topk_carry, pending, true);
  // An attention-DP shard without rows still joined the layer's collectives.
  if (hidden.size(0)) shared_head_norm_->forward_residual(hidden, residual);
  return hidden;
}

}  // namespace qvac_grid
