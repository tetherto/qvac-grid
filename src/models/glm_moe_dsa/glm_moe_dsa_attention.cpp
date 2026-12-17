// GlmMoeDsaForCausalLM DSA attention over the shared DSA pool, backend and
// V3.2 indexer (DeepseekV2AttentionMLA forward_absorb_prepare/core with
// is_deepseek_dsa, unpooled index keys and a RoPE tail).

#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/layers/attention/dsa_indexer.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_seams.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <string>

#include <stdexcept>

namespace qvac_grid {

std::unique_ptr<AttentionBackend> make_glm_moe_dsa_attention_backend(
    const GlmMoeDsaAttentionSettings& settings, DSATokenToKVPool& pool,
    RequestToTokenPool& requests, const PackageKernels& kernels) {
  if (!settings.runtime || !settings.runtime->topk)
    throw std::invalid_argument("GlmMoeDsa DSA backend needs the rank's top-k v2 operations");
  const auto& g = settings.geometry;
  DsaAttentionOptions options;
  options.index_topk = g.index_topk;
  options.local_heads = g.local_heads;
  options.use_gdc = settings.use_gdc;
  // set_dsa_prefill_impl: short extends (max seq <= the dense threshold)
  // take MHA_ONE_SHOT through the TRT-LLM ragged kernel.
  options.supports_mha_one_shot = true;
  options.dense_prefill_kv_len_threshold = settings.dense_prefill_kv_len_threshold;
  options.sparse_backend = settings.decode_backend;
  options.dense_backend = settings.prefill_backend;
  options.max_queries = settings.max_queries;
  options.trtllm_workspace = settings.trtllm_workspace;
  return std::make_unique<DsaAttentionBackend>(pool, requests, kernels, nullptr, options,
                                               settings.runtime->topk);
}

namespace {
class GlmMoeDsaSparseMla final : public GlmMoeDsaLayerAttention {
 public:
  GlmMoeDsaSparseMla(const GlmMoeDsaAttentionSettings& settings, const GlmMoeDsaLayerSpec& spec,
                     GlmMoeDsaMlaWeights weights, std::optional<GlmMoeDsaIndexerWeights> indexer,
                     std::shared_ptr<RotaryEmbedding> rope, const PackageKernels& kernels)
      : g_(settings.geometry), spec_(spec), weights_(weights), indexer_weights_(indexer),
        rope_(std::move(rope)), runtime_(settings.runtime),
        share_mtp_(settings.index_share_for_mtp_iteration),
        mqa_(settings.geometry.local_heads, settings.geometry.kv_lora_rank + settings.geometry.qk_rope_head_dim,
             settings.geometry.softmax_scale, 1, spec.layer_id, settings.geometry.kv_lora_rank),
        mha_(settings.geometry.local_heads, settings.geometry.qk_nope_head_dim + settings.geometry.qk_rope_head_dim,
             settings.geometry.softmax_scale, settings.geometry.local_heads, spec.layer_id,
             settings.geometry.v_head_dim),
        kernels_(kernels), use_gdc_(settings.use_gdc) {
    if (!weights_.w_kc || !weights_.w_vc || !rope_ || !runtime_)
      throw std::invalid_argument("GlmMoeDsa attention needs W_KC/W_VC, the rotary table and the DSA runtime");
    // _jit_fused_rope_module(is_neox, rope_dim, bf16, bf16) with PDL as
    // is_arch_support_pdl(); a package without it refuses by name.
    const auto rope_id = std::string("fused_rope_") + (g_.rope_is_neox ? "true" : "false") + "_" +
        std::to_string(g_.qk_rope_head_dim) + "_" + (settings.use_gdc ? "true" : "false") + "_bf16_t_bf16_t";
    rope_function_ = kernels.tvm_function(
        !kernels.has_module(rope_id) && kernels.has_module("sgl_kernel_jit_" + rope_id)
            ? "sgl_kernel_jit_" + rope_id : rope_id, "run_rope");
    if (indexer_weights_) {
      DsaIndexerConfig config;
      config.n_heads = g_.index_n_heads;
      config.head_dim = g_.index_head_dim;
      config.rope_head_dim = g_.qk_rope_head_dim;
      config.index_topk = g_.index_topk;
      config.use_pdl = settings.use_gdc;
      config.rope_interleave = !g_.indexer_rope_is_neox;
      // The indexer's get_rope_wrapper uses the same rotary geometry as the
      // MLA table; only the application style (interleaved) differs.
      indexer_ = std::make_unique<DsaIndexer>(config, *indexer_weights_->k_norm_weight,
          *indexer_weights_->k_norm_bias, rope_->cos_sin_cache, kernels);
    }
  }

  at::Tensor forward(const GlmMoeDsaMlaInputs& in, ForwardBatch& batch, at::Tensor& carry) override {
    auto& backend = get_attn_backend();
    const auto* metadata = dynamic_cast<const DsaAttentionMetadata*>(backend.forward_metadata.get());
    if (!metadata) throw std::logic_error("GlmMoeDsa attention requires DSA forward metadata");
    if (metadata->use_mha) return forward_mha_one_shot(in, batch, *metadata, backend);
    // forward_mla: shared target layers reuse the carry; NEXTN computes its
    // own only without a carry (index_share_for_mtp_iteration).
    const bool run_indexer = indexer_ && (!spec_.is_nextn || !share_mtp_ || !carry.defined());
    if (run_indexer) {
      if (!runtime_->pool || !runtime_->topk)
        throw std::logic_error("GlmMoeDsa indexer before the DSA pool is bound");
      const auto tokens = in.hidden.size(0);
      auto query = indexer_weights_->wq_b->forward(in.q_lora).view({tokens, g_.index_n_heads, g_.index_head_dim});
      auto kw = indexer_weights_->wk_weights_proj->forward(in.hidden);
      DsaIndexerInputs inputs{query.contiguous(), kw.narrow(1, 0, g_.index_head_dim),
                              kw.narrow(1, g_.index_head_dim, g_.index_n_heads)};
      carry = indexer_->forward(inputs, in.positions, spec_.layer_id, batch, backend, *runtime_->pool,
                                *runtime_->topk, true);
    }
    if (!carry.defined()) throw std::logic_error("GlmMoeDsa shared DSA layer has no top-k producer");
    const auto tokens = in.q.size(0);
    auto q_nope = in.q.narrow(-1, 0, g_.qk_nope_head_dim);
    auto q_pe = in.q.narrow(-1, g_.qk_nope_head_dim, g_.qk_rope_head_dim);
    // forward_absorb_prepare: q_nope @ W_KC per head (bmm), RoPE left to the
    // backend's fused rope_quantize.
    // The bmm writes [heads, tokens, kv_lora_rank] straight into the
    // [tokens, heads, kv_lora_rank] rows the backend reads (as W_VC's output
    // below), instead of a strided copy of the whole query afterwards.
    auto absorbed = at::empty({tokens, g_.local_heads, g_.kv_lora_rank}, in.q.options());
    auto absorbed_heads = absorbed.transpose(0, 1);
    at::bmm_out(absorbed_heads, q_nope.transpose(0, 1), *weights_.w_kc);
    DsaAttentionForwardArgs args;
    args.topk_indices = carry;
    args.q_rope = q_pe;
    args.k_rope = in.k_pe;
    args.cos_sin_cache = rope_->cos_sin_cache;
    args.is_neox = g_.rope_is_neox;
    auto latent = in.kv_c.unsqueeze(1);
    auto output = mqa_.forward(absorbed, latent, latent, batch, true, &args);
    // forward_absorb_core: attn_output @ W_VC per head.
    auto value = at::empty({tokens, g_.local_heads * g_.v_head_dim}, output.options());
    auto destination = value.view({tokens, g_.local_heads, g_.v_head_dim}).transpose(0, 1);
    at::bmm_out(destination, output.reshape({tokens, g_.local_heads, g_.kv_lora_rank}).transpose(0, 1),
                *weights_.w_vc);
    return value;
  }

 private:
  // MHA_ONE_SHOT short prefill: RoPE in place, latent rows into the pool, kv_b expansion
  // of the live (or, with a cached prefix, pool) latent, dense ragged MHA.
  at::Tensor forward_mha_one_shot(const GlmMoeDsaMlaInputs& in, ForwardBatch& batch,
                                  const DsaAttentionMetadata& metadata, AttentionBackend& backend) {
    if (!runtime_->pool) throw std::logic_error("GlmMoeDsa MHA prefill before the DSA pool is bound");
    auto& pool = *runtime_->pool;
    const auto tokens = in.q.size(0);
    const auto rope = g_.qk_rope_head_dim, nope = g_.qk_nope_head_dim;
    // forward_dsa_indexer_for_mha: fill the index-key cache only.
    if (indexer_) {
      auto query = indexer_weights_->wq_b->forward(in.q_lora).view({tokens, g_.index_n_heads, g_.index_head_dim});
      auto kw = indexer_weights_->wk_weights_proj->forward(in.hidden);
      DsaIndexerInputs inputs{query.contiguous(), kw.narrow(1, 0, g_.index_head_dim),
                              kw.narrow(1, g_.index_head_dim, g_.index_n_heads)};
      (void)indexer_->forward(inputs, in.positions, spec_.layer_id, batch, backend, pool, *runtime_->topk, false);
    }
    // rotary_emb(positions, q_pe, k_pe): apply_rope_inplace (FusedRopeKernel).
    // q is the q_b output, so q[..., nope:] is rotated in place. K has one
    // head; give it q's head stride, as the kernel matches both.
    auto q = in.q;
    auto q_pe = q.narrow(-1, nope, rope);
    auto k_pe = in.k_pe.as_strided({tokens, 1, rope}, {in.k_pe.stride(0), q.stride(1), 1});
    if (tokens)
      tvm_ffi_call(rope_function_, q.device(), q_pe, k_pe, rope_->cos_sin_cache, in.positions);
    pool.set_mla_kv_buffer(kernels_, spec_.layer_id, batch.out_cache_loc, in.kv_c, in.k_pe, use_gdc_);
    at::Tensor kv_a = in.kv_c, k_rope = in.k_pe;
    if (metadata.mha_one_shot_kv_indices.defined()) {
      // _get_mla_kv_buffer(indices, q.dtype): raw TRT-LLM FP8 rows cast back.
      auto rows = pool.get_key_buffer(spec_.layer_id).reshape({-1, g_.kv_lora_rank + rope})
                      .index_select(0, metadata.mha_one_shot_kv_indices).to(q.scalar_type());
      kv_a = rows.narrow(1, 0, g_.kv_lora_rank);
      k_rope = rows.narrow(1, g_.kv_lora_rank, rope);
    }
    auto kv = weights_.kv_b_proj->forward(kv_a.contiguous())
                  .view({-1, g_.local_heads, nope + g_.v_head_dim});
    // _concat_and_cast_mha_k.
    auto k = at::empty({kv.size(0), g_.local_heads, nope + rope}, kv.options());
    k.narrow(-1, 0, nope).copy_(kv.narrow(-1, 0, nope));
    k.narrow(-1, nope, rope).copy_(k_rope.reshape({-1, 1, rope}).expand({kv.size(0), g_.local_heads, rope}));
    auto v = kv.narrow(-1, nope, g_.v_head_dim).contiguous();
    auto output = mha_.forward(q.contiguous(), k, v, batch, false);
    return output.reshape({tokens, g_.local_heads * g_.v_head_dim});
  }

  GlmMoeDsaGeometry g_;
  GlmMoeDsaLayerSpec spec_;
  GlmMoeDsaMlaWeights weights_;
  std::optional<GlmMoeDsaIndexerWeights> indexer_weights_;
  std::shared_ptr<RotaryEmbedding> rope_;
  std::shared_ptr<GlmMoeDsaDsaRuntime> runtime_;
  bool share_mtp_;
  RadixAttention mqa_, mha_;
  std::unique_ptr<DsaIndexer> indexer_;
  const PackageKernels& kernels_;
  TVMFFISafeCallType rope_function_ = nullptr;
  bool use_gdc_ = false;
};
}  // namespace

std::unique_ptr<GlmMoeDsaLayerAttention> make_glm_moe_dsa_layer_attention(
    const GlmMoeDsaAttentionSettings& settings, const GlmMoeDsaLayerSpec& spec,
    GlmMoeDsaMlaWeights weights, std::optional<GlmMoeDsaIndexerWeights> indexer,
    std::shared_ptr<RotaryEmbedding> rope, const PackageKernels& kernels) {
  return std::make_unique<GlmMoeDsaSparseMla>(settings, spec, weights, indexer, std::move(rope), kernels);
}

}  // namespace qvac_grid
