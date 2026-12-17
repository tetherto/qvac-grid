#include "qvac_grid/models/glm5_next/glm5_next_attention.h"
#include "qvac_grid/models/glm5_next/glm5_next_memory.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <cmath>

namespace qvac_grid {
Glm5NextAttention::Glm5NextAttention(ModelWeights& weights, const Glm5NextConfig& config,
    const QuantizationConfig* quant, const std::string& prefix, std::int64_t layer,
    const PackageKernels& kernels, const at::Device& device, LinearParallelGroup group, bool is_nextn)
    : kernels_(kernels), heads_(config.integer("num_attention_heads") / group.world_size),
      q_rank_(config.integer("q_lora_rank")), kv_rank_(config.integer("kv_lora_rank")),
      q_dim_(config.integer("qk_nope_head_dim")), v_dim_(config.integer("v_head_dim")), layer_(layer),
      mqa_(heads_, kv_rank_, std::pow(q_dim_, -0.5), 1, layer, kv_rank_),
      mha_(heads_, q_dim_, std::pow(q_dim_, -0.5), heads_, layer, v_dim_) {
  config.validate_tensor_parallel_size(group.world_size);
  is_nextn_ = is_nextn;
  if (is_nextn && (layer != 0 || quant))
    throw std::invalid_argument("GLM NEXTN MLA requires unquantized draft layer 0");
  if ((!is_nextn && config.is_kda_layer(layer)) || config.integer("qk_rope_head_dim") || q_rank_ <= 0)
    throw std::invalid_argument("GLM MLA requires a NoPE DSA layer and Q LoRA");
  const auto hidden = config.integer("hidden_size");
  LinearOptions options;
  options.device = device; options.tp_group = group; options.bias = false;
  options.kernels = &kernels; options.quant_config = quant;
  const auto add = [&](const std::string& suffix) { options.prefix = prefix + suffix; };
  add(".fused_qkv_a_proj_with_mqa");
  fused_a_ = std::make_unique<ReplicatedLinear>(hidden, q_rank_ + kv_rank_, options);
  weights.add(*fused_a_, options.prefix);
  add(".q_b_proj");
  q_b_ = std::make_unique<ColumnParallelLinear>(q_rank_, config.integer("num_attention_heads") * q_dim_, options);
  weights.add(*q_b_, options.prefix);
  add(".kv_b_proj");
  kv_b_ = std::make_unique<ColumnParallelLinear>(kv_rank_, config.integer("num_attention_heads") * (q_dim_ + v_dim_), options);
  weights.add(*kv_b_, options.prefix);
  // The BF16 absorbed BMM requires an unquantized kv_b_proj. Other quantization
  // methods would need their own post-load absorption.
  if (kv_b_->parameter_names() != std::vector<std::string>{"weight"} ||
      kv_b_->param("weight").data.scalar_type() != at::kBFloat16)
    throw std::invalid_argument("GLM MLA quantized kv_b absorption is not implemented");
  add(".o_proj");
  out_ = std::make_unique<RowParallelLinear>(config.integer("num_attention_heads") * v_dim_, hidden, options, true, false);
  weights.add(*out_, options.prefix);
  const auto eps = config.text_config().object().at("rms_norm_eps").number();
  q_norm_ = std::make_unique<RMSNorm>(weights, prefix + ".q_a_layernorm.weight", q_rank_, eps, kernels, device);
  kv_norm_ = std::make_unique<RMSNorm>(weights, prefix + ".kv_a_layernorm.weight", kv_rank_, eps, kernels, device);
  mqa_.initialize_quantization(weights, quant, prefix + ".attn_mqa", device);
  mha_.initialize_quantization(weights, quant, prefix + ".attn_mha", device);
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()));
  use_gdc_ = major >= 9;
  const auto fused_gemm = [&](const LinearBase& linear) -> TVMFFISafeCallType {
    const auto& w = linear.param("weight").data;
    if (w.scalar_type() != at::kBFloat16 || w.size(0) % 16 || w.size(1) % 256 || major < 9)
      return nullptr;
    return kernels.tvm_function("sgl_kernel_jit_dsv3_fused_a_gemm_" +
        std::to_string(w.size(1)) + "_" + std::to_string(w.size(0)) + "_true", "dsv3_fused_a_gemm");
  };
  fused_a_gemm_ = fused_gemm(*fused_a_);
  const auto& qb = q_b_->param("weight").data;
  // Only verified local Q-B shapes take the fused GEMM; Q-A has no such gate.
  if ((qb.size(0) == 2048 || qb.size(0) == 4096) && qb.size(1) == 2048)
    q_b_gemm_ = fused_gemm(*q_b_);
  bool owns_indexer = is_nextn;
  if (!is_nextn) {
    const auto descriptor = glm5_next_dsa_pool_descriptor(config, 64 * config.integer("index_kpool"));
    const auto slot = std::find(descriptor.layer_ids.begin(), descriptor.layer_ids.end(), layer) - descriptor.layer_ids.begin();
    owns_indexer = !descriptor.skip_topk_layers.at(slot);
  }
  if (owns_indexer) {
    DsaIndexerOptions index;
    index.hidden_size = hidden; index.q_lora_rank = q_rank_;
    index.n_heads = config.integer("index_n_heads"); index.head_dim = config.integer("index_head_dim");
    index.pool_size = config.integer("index_kpool"); index.index_topk = config.integer("index_topk");
    indexer_ = std::make_unique<DsaIndexerKPool>(weights, prefix + ".indexer", index, options, kernels);
  }
  weights.post_load_weights.push_back([this] {
    auto w = kv_b_->param("weight").data.view({heads_, q_dim_ + v_dim_, kv_rank_});
    w_kc_ = w.narrow(1, 0, q_dim_).transpose(1, 2).contiguous().transpose(1, 2);
    w_vc_ = w.narrow(1, q_dim_, v_dim_).contiguous().transpose(1, 2);
  });
}
bool Glm5NextAttention::should_run_indexer(const at::Tensor& carried) const {
  // Shared target layers never recompute; NEXTN may compute only when no carry
  // is available. Dense prefill calls without carry.
  return indexer_ && (!is_nextn_ || !carried.defined());
}
Glm5NextMlaProjections Glm5NextAttention::project(const at::Tensor& hidden, bool absorbed) const {
  auto latent = fused_a_gemm_ && hidden.size(0) >= 1 && hidden.size(0) <= 16
      ? at::empty({hidden.size(0), q_rank_ + kv_rank_}, hidden.options()) : fused_a_->forward(hidden);
  if (fused_a_gemm_ && hidden.size(0) >= 1 && hidden.size(0) <= 16)
    tvm_ffi_call(fused_a_gemm_, hidden.device(), hidden, fused_a_->param("weight").data.t(), latent);
  auto q_lora = q_norm_->forward(latent.narrow(-1, 0, q_rank_));
  auto kv = kv_norm_->forward(latent.narrow(-1, q_rank_, kv_rank_));
  auto query = absorbed && q_b_gemm_ && hidden.size(0) >= 1 && hidden.size(0) <= 16
      ? at::empty({hidden.size(0), heads_ * q_dim_}, hidden.options()) : q_b_->forward(q_lora);
  if (absorbed && q_b_gemm_ && hidden.size(0) >= 1 && hidden.size(0) <= 16)
    tvm_ffi_call(q_b_gemm_, hidden.device(), q_lora, q_b_->param("weight").data.t(), query);
  return {q_lora, query.view({-1, heads_, q_dim_}), kv};
}
at::Tensor Glm5NextAttention::absorb_query(const at::Tensor& q) const {
  if (!w_kc_.defined()) throw std::logic_error("GLM MLA absorption before loading");
  return at::bmm(q.transpose(0, 1), w_kc_).transpose(0, 1);
}
at::Tensor Glm5NextAttention::expand_kv(const at::Tensor& latent) const {
  // Cached latent rows are read in the projection dtype. Raw TRT-LLM FP8 KV has
  // unit scale; the unprefixed path keeps live BF16 rows.
  return kv_b_->forward(latent.to(kv_b_->param("weight").data.scalar_type()))
      .view({-1, heads_, q_dim_ + v_dim_});
}
at::Tensor Glm5NextAttention::output_projection(const at::Tensor& output, bool absorbed) const {
  if (!absorbed) return out_->forward(output.reshape({-1, heads_ * v_dim_}));
  auto value = at::empty({output.size(0), heads_ * v_dim_}, output.options());
  auto destination = value.view({-1, heads_, v_dim_}).transpose(0, 1);
  at::bmm_out(destination, output.reshape({-1, heads_, kv_rank_}).transpose(0, 1), w_vc_);
  return out_->forward(value);
}
at::Tensor Glm5NextAttention::forward(const at::Tensor& hidden, ForwardBatch& batch,
    DSATokenToKVPool& pool, TopkV2Ops& topk, at::Tensor& carried) const {
  // An empty local attention shard skips projections/metadata. StageBoundary
  // owns the output reduction.
  if (hidden.size(0) == 0 || is_idle(batch.forward_mode)) return hidden;
  auto& backend = get_attn_backend();
  auto* metadata = dynamic_cast<DsaIndexerMetadata*>(backend.get_indexer_metadata(layer_, batch));
  if (!metadata) throw std::logic_error("GLM MLA requires DSA forward metadata");
  // The hybrid backend exposes the dense decision on its full-attention child.
  auto* full = &backend;
  if (auto* hybrid = dynamic_cast<HybridLinearAttnBackend*>(full)) full = &hybrid->backend_for_layer(layer_);
  const auto* attention = dynamic_cast<DsaAttentionMetadata*>(full->forward_metadata.get());
  if (!attention) throw std::logic_error("GLM MLA requires typed DSA attention metadata");
  auto p = project(hidden, !attention->use_mha);
  if (should_run_indexer(attention->use_mha ? at::Tensor() : carried))
    carried = indexer_->forward(p.q_lora, hidden, layer_, batch, backend, pool, topk, !attention->use_mha);
  if (attention->use_mha) {
    const auto kv_scale = attention->use_fp8_k_scale
        ? std::optional(mqa_.k_scale_float.value_or(1.0)) : std::nullopt;
    pool.set_mla_kv_buffer(kernels_, layer_, batch.out_cache_loc, p.latent.unsqueeze(1), use_gdc_, kv_scale);
    auto kv = p.latent;
    if (attention->mha_one_shot_kv_indices.defined()) {
      // get_mla_kv_buffer(..., dst_dtype=q.dtype): an FP8 pool is read back in the latent dtype.
      kv = pool.get_key_buffer(layer_).reshape({-1, kv_rank_}).index_select(0,
          attention->mha_one_shot_kv_indices.to(at::kLong)).to(p.latent.scalar_type());
      if (kv_scale && *kv_scale != 1.0) kv.mul_(*kv_scale);
    }
    auto expanded = expand_kv(kv);
    // forward_normal_one_shot_core: K/V cover every token, the prefix too.
    auto output = mha_.forward(p.query, expanded.narrow(-1, 0, q_dim_),
        expanded.narrow(-1, q_dim_, v_dim_), batch, false, nullptr, expanded.size(0));
    return output_projection(output, false);
  }
  if (!carried.defined()) throw std::logic_error("GLM shared DSA top-k has no producer");
  DsaAttentionForwardArgs args; args.topk_indices = carried;
  auto output = mqa_.forward(absorb_query(p.query), p.latent.unsqueeze(1), p.latent.unsqueeze(1), batch, true, &args);
  return output_projection(output, true);
}
}  // namespace qvac_grid
