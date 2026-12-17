#include "qvac_grid/models/dflash/dflash_model.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/kernels/table_qk_norm_rope.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <algorithm>
#include <cmath>

namespace qvac_grid {
namespace {
const json::Value* field(const json::Value& v, std::string_view key) {
  const auto it = v.object().find(key);
  return it == v.object().end() ? nullptr : &it->second;
}
std::int64_t integer(const json::Value& v, std::string_view key, std::int64_t fallback) {
  const auto* f = field(v, key); return f ? f->integer() : fallback;
}
double number(const json::Value& v, std::string_view key, double fallback) {
  const auto* f = field(v, key); return f ? f->number() : fallback;
}
bool boolean(const json::Value& v, std::string_view key, bool fallback) {
  const auto* f = field(v, key); return f ? f->boolean() : fallback;
}
LinearOptions linear(LinearOptions o, std::string prefix, bool bias = false) {
  o.prefix = std::move(prefix); o.bias = bias; o.skip_bias_add = false;
  return o;
}
const PackageKernels& package(const LinearOptions& o) {
  if (!o.kernels || !o.device.is_cuda() || o.params_dtype != at::kBFloat16)
    throw std::invalid_argument("DFlash draft backbone currently requires a CUDA BF16 kernel package");
  return *o.kernels;
}
std::int64_t heads(const DFlashModelConfig& c, const LinearOptions& o, bool kv) {
  const auto tp = o.tp_group.world_size;
  if (tp <= 0 || c.num_heads <= 0 || c.num_kv_heads <= 0 || c.num_heads % tp ||
      (c.num_kv_heads >= tp ? c.num_kv_heads % tp : tp % c.num_kv_heads))
    throw std::invalid_argument("DFlashAttention requires TP-divisible query heads and divisible or replicated KV heads");
  return kv ? std::max<std::int64_t>(1, c.num_kv_heads / tp) : c.num_heads / tp;
}
std::shared_ptr<RotaryEmbedding> make_rotary(const DFlashModelConfig& c, const LinearOptions& o) {
  auto options = c.rope;
  options.device = o.device;
  return get_rope(options);
}
bool checkpoint_local_window(const json::Value& config) {
  // Checkpoint-local window eligibility, kept behind the draft architecture.
  const auto* architectures = field(config, "architectures");
  bool eligible = false;
  if (architectures && !architectures->is_null())
    for (const auto& a : architectures->array())
      eligible |= a.string() == "DFlashDraftModel" || a.string() == "Qwen3DSparkModel";
  if (!eligible || !boolean(config, "has_embed_tokens", false) || boolean(config, "has_lm_head", false)) return false;
  const auto* quant = field(config, "quantization_config");
  if (!quant || quant->is_null()) return false;
  const auto* algorithm = field(*quant, "quant_algo");
  if (!algorithm || algorithm->is_null() || algorithm->string() != "W4A16_NVFP4") return false;
  const auto* draft = field(config, "dflash_config");
  const auto get = [&](std::string_view key) {
    if (draft && draft->is_object()) if (const auto* f = field(*draft, key)) return f;
    return field(config, key);
  };
  const auto* targets = get("target_layer_ids");
  const auto* auxiliary = field(config, "eagle_aux_hidden_state_layer_ids");
  if (!targets || targets->is_null() || !auxiliary || auxiliary->is_null() || targets->array().empty() ||
      targets->array().size() != auxiliary->array().size()) return false;
  for (std::size_t i = 0; i < targets->array().size(); ++i)
    if (targets->array()[i].integer() + 1 != auxiliary->array()[i].integer()) return false;
  const auto* anchor = get("sample_from_anchor");
  return anchor && anchor->is_boolean() && !anchor->boolean();
}
}

DFlashModelConfig DFlashModelConfig::from_json(const json::Value& v) {
  DFlashModelConfig c;
  c.hf_config = v;
  c.draft = parse_dflash_draft_config(v);
  c.hidden_size = integer(v, "hidden_size", 0);
  c.intermediate_size = integer(v, "intermediate_size", 0);
  c.num_layers = integer(v, "num_hidden_layers", 0);
  const auto* vocab = field(v, "vocab_size");
  c.vocab_size = vocab && !vocab->is_null() ? vocab->integer() : 0;
  c.num_heads = integer(v, "num_attention_heads", 0);
  if (c.hidden_size <= 0 || c.num_heads <= 0 || c.num_layers < 0)
    throw std::invalid_argument("DFlash draft requires positive hidden_size/num_attention_heads and nonnegative num_hidden_layers");
  c.num_kv_heads = integer(v, "num_key_value_heads", c.num_heads);
  c.head_dim = integer(v, "head_dim", c.hidden_size / c.num_heads);
  c.norm_eps = number(v, "rms_norm_eps", 1e-6);
  c.attention_bias = boolean(v, "attention_bias", false);
  c.use_gemma_norm = boolean(v, "use_gemma_norm", false);
  const auto* act = field(v, "hidden_act");
  c.hidden_act = act ? act->string() : "silu";
  if (c.hidden_act == "swigluoai") {
    c.swiglu_alpha = v.object().at("swiglu_alpha").number();
    c.swiglu_limit = v.object().at("swiglu_limit").number();
  }
  c.rope.head_size = c.rope.rotary_dim = c.head_dim;
  c.rope.max_position = integer(v, "max_position_embeddings", 32768);
  c.rope.base = number(v, "rope_theta", 10000);
  auto* scaling = field(v, "rope_parameters");
  if (!scaling || scaling->is_null()) scaling = field(v, "rope_scaling");
  if (scaling && !scaling->is_null()) {
    c.rope.rope_scaling = *scaling;
    c.rope.base = number(*scaling, "rope_theta", c.rope.base);
  }
  c.rope.partial_rotary_factor = number(v, "partial_rotary_factor", 1.0);
  if (scaling && !scaling->is_null() && field(*scaling, "rope_dim")) {
    c.rope.rotary_dim = integer(*scaling, "rope_dim", c.head_dim);
    c.rope.partial_rotary_factor = 1.0;
    auto fields = scaling->object();
    for (auto key : {"rope_dim", "partial_rotary_factor", "mrope_section", "mrope_interleaved"})
      fields.erase(key);
    c.rope.rope_scaling = json::Value(std::move(fields));
  }
  c.rope.is_neox_style = boolean(v, "rope_is_neox_style", boolean(v, "is_neox_style", true));
  return c;
}

std::pair<std::int64_t, AttentionType> DFlashModelConfig::attention_params(std::int64_t layer) const {
  const auto types = get_dflash_layer_types(hf_config);
  if (!types) return {-1, AttentionType::ENCODER_ONLY};
  if (layer < 0 || layer >= static_cast<std::int64_t>(types->size()))
    throw std::invalid_argument("DFLASH config.layer_types must contain one entry per draft layer");
  const auto& type = types->at(layer);
  if (!type.is_string() || (type.string() != "full_attention" && type.string() != "sliding_attention"))
    throw std::invalid_argument("Unsupported DFLASH draft layer type at layer " + std::to_string(layer));
  auto attention = type.string() == "sliding_attention" ? AttentionType::DECODER : AttentionType::ENCODER_ONLY;
  const auto* text = field(hf_config, "text_config");
  const auto* causal = field(text && !text->is_null() ? *text : hf_config, "is_causal");
  if (causal && !causal->is_null()) attention = causal->boolean() ? AttentionType::DECODER : AttentionType::ENCODER_ONLY;
  if (type.string() == "full_attention") return {-1, attention};
  // Checkpoint-local eligibility is architecture-owned.
  const auto window = get_dflash_attention_sliding_window_size(hf_config, checkpoint_local_window(hf_config));
  if (!window) throw std::invalid_argument("DFLASH sliding attention requires a window");
  return {*window, attention};
}

DFlashNorm::DFlashNorm(ModelWeights& w, const std::string& name, std::int64_t width,
    const DFlashModelConfig& c, const LinearOptions& o, bool residual) {
  if (c.use_gemma_norm) gemma_ = std::make_unique<GemmaRmsNorm>(w, name, width, c.norm_eps, package(o), o.device);
  else plain_ = std::make_unique<RMSNorm>(w, name, width, c.norm_eps, package(o), o.device,
      residual, deterministic_inference());
}
at::Tensor DFlashNorm::forward(const at::Tensor& x) const {
  return plain_ ? plain_->forward(x) : gemma_->forward(x);
}
void DFlashNorm::forward_residual(at::Tensor& h, at::Tensor& r) const {
  if (plain_) plain_->forward_residual(h, r); else gemma_->forward_residual(h, r);
}

DFlashAttention::DFlashAttention(ModelWeights& w, const std::string& prefix,
    const DFlashModelConfig& c, std::int64_t layer, LinearOptions o)
    : kernels_(package(o)), head_dim_(c.head_dim),
      q_size_(heads(c, o, false) * c.head_dim), kv_size_(heads(c, o, true) * c.head_dim),
      eps_(c.norm_eps), v_scale_(c.draft.attention_value_scale),
      qkv_proj_(c.hidden_size, c.head_dim, c.num_heads, c.num_kv_heads,
          linear(o, prefix + ".qkv_proj", c.attention_bias)),
      o_proj_(c.num_heads * c.head_dim, c.hidden_size,
          linear(o, prefix + ".o_proj", c.attention_bias)),
      rope_(make_rotary(c, o)),
      attn_(heads(c, o, false), c.head_dim, std::pow(c.head_dim, -0.5), heads(c, o, true), layer) {
  // Preparatory model only: never silently substitute a different QK/RoPE or
  // sink implementation for a configuration this model does not implement.
  if (c.use_gemma_norm || rope_->options.rotary_dim != c.head_dim || !rope_->options.is_neox_style)
    throw std::invalid_argument("DFlashAttention non-table QK norm/RoPE is not implemented yet");
  if (c.draft.attention_sink_bias)
    throw std::invalid_argument("DFlashAttention sink backend integration is not implemented yet");
  w.add(qkv_proj_, prefix + ".qkv_proj"); w.add(o_proj_, prefix + ".o_proj");
  q_norm_ = std::make_unique<DFlashNorm>(w, prefix + ".q_norm.weight", c.head_dim, c, o, false);
  k_norm_ = std::make_unique<DFlashNorm>(w, prefix + ".k_norm.weight", c.head_dim, c, o, false);
  q_weight_ = w.parameters.at(prefix + ".q_norm.weight")->data;
  k_weight_ = w.parameters.at(prefix + ".k_norm.weight")->data;
  const auto [window, type] = c.attention_params(layer);
  attn_.sliding_window_size = window; attn_.attn_type = type;
  attn_.initialize_quantization(w, o.quant_config, prefix + ".attn", o.device);
}
at::Tensor DFlashAttention::forward(const at::Tensor& positions, const at::Tensor& hidden,
    ForwardBatch& batch) const {
  auto qkv = qkv_proj_.forward(hidden);
  table_qk_norm_rope_(kernels_, qkv, positions, q_weight_, k_weight_, rope_->cos_sin_cache,
      q_size_ / head_dim_, kv_size_ / head_dim_, head_dim_, eps_);
  const auto chunks = qkv.split_with_sizes({q_size_, kv_size_, kv_size_}, -1);
  auto v = v_scale_ ? chunks[2] * *v_scale_ : chunks[2];
  return o_proj_.forward(attn_.forward(chunks[0], chunks[1], v, batch));
}
std::pair<at::Tensor, at::Tensor> DFlashAttention::kv_proj_only(const at::Tensor& hidden) const {
  at::Tensor kv;
  if (dynamic_cast<const UnquantizedLinearMethod*>(&qkv_proj_.quant_method())) {
    auto weight = qkv_proj_.param("weight").data.slice(0, q_size_, q_size_ + 2 * kv_size_);
    auto bias = qkv_proj_.bias();
    if (bias) bias = bias->slice(0, q_size_, q_size_ + 2 * kv_size_);
    kv = batch_invariant::linear(hidden, weight, &kernels_, bias);
  } else kv = qkv_proj_.forward(hidden).slice(-1, q_size_, q_size_ + 2 * kv_size_);
  auto chunks = kv.split(kv_size_, -1);
  return {chunks[0], v_scale_ ? chunks[1] * *v_scale_ : chunks[1]};
}
at::Tensor DFlashAttention::apply_k_norm(const at::Tensor& k) const {
  return k_norm_->forward(k.reshape({-1, head_dim_})).view_as(k);
}
at::Tensor DFlashAttention::apply_k_rope(const at::Tensor& positions, at::Tensor k) const {
  auto dummy_q = at::empty_like(k);
  const auto tokens = k.size(0);
  const auto dim = rope_->options.rotary_dim;
  table_rope_inplace(kernels_, dummy_q.view({tokens, kv_size_ / head_dim_, head_dim_}).slice(-1, 0, dim),
      k.view({tokens, kv_size_ / head_dim_, head_dim_}).slice(-1, 0, dim),
      rope_->cos_sin_cache, positions, rope_->options.is_neox_style);
  return k;
}
std::optional<FusedKVMaterializeLayer> DFlashAttention::fused_context_kv_layer() const {
  if (!dynamic_cast<const UnquantizedLinearMethod*>(&qkv_proj_.quant_method()) ||
      qkv_proj_.bias().has_value() || !rope_->options.is_neox_style) return std::nullopt;
  for (const auto& scale : {attn_.k_scale, attn_.v_scale}) {
    if (!scale.defined()) continue;
    const auto value = scale.item<double>();
    // Python math.isclose(value, 1.0), including its non-finite behavior.
    if (!std::isfinite(value) || std::abs(value - 1.0) > 1e-9 * std::max(std::abs(value), 1.0))
      return std::nullopt;
  }
  return FusedKVMaterializeLayer{qkv_proj_.param("weight").data, k_weight_, rope_,
      q_size_, kv_size_ / head_dim_, head_dim_, eps_};
}

DFlashMLP::DFlashMLP(ModelWeights& w, const std::string& prefix,
    const DFlashModelConfig& c, LinearOptions o)
    : kernels_(package(o)),
      gate_up_proj_(c.hidden_size, {c.intermediate_size, c.intermediate_size}, linear(o, prefix + ".gate_up_proj")),
      down_proj_(c.intermediate_size, c.hidden_size, linear(o, prefix + ".down_proj")),
      activation_(c.hidden_act), alpha_(c.swiglu_alpha), limit_(c.swiglu_limit) {
  if (c.intermediate_size <= 0) throw std::invalid_argument("Invalid intermediate_size for DFlash MLP");
  if (activation_ != "silu" && activation_ != "swigluoai")
    throw std::invalid_argument("Unsupported DFlash activation: " + activation_ + ". Supported activations are silu and swigluoai.");
  w.add(gate_up_proj_, prefix + ".gate_up_proj"); w.add(down_proj_, prefix + ".down_proj");
}
at::Tensor DFlashMLP::forward(const at::Tensor& x) const {
  auto projected = gate_up_proj_.forward(x);
  at::Tensor activated;
  if (activation_ == "silu") {
    activated = at::empty({projected.size(0), projected.size(1) / 2}, projected.options());
    tvm_ffi_call(kernels_.tvm_function("activation_bf16_t_true", "run_activation"),
        projected.device(), projected, activated, std::string("silu"));
  } else {
    // No standalone kernel exists for this activation. ATen keeps its FP32
    // intermediates and single output cast.
    const auto chunks = projected.to(at::kFloat).chunk(2, -1);
    auto gate = chunks[0].clamp_max(limit_);
    auto up = chunks[1].clamp(-limit_, limit_);
    activated = (gate * at::sigmoid(gate * alpha_) * (up + 1)).to(projected.scalar_type());
  }
  return down_proj_.forward(activated);
}

DFlashDecoderLayer::DFlashDecoderLayer(ModelWeights& w, const std::string& prefix,
    const DFlashModelConfig& c, std::int64_t layer, LinearOptions o)
    : self_attn(w, prefix + ".self_attn", c, layer, o),
      input_layernorm_(w, prefix + ".input_layernorm.weight", c.hidden_size, c, o, true),
      post_attention_layernorm_(w, prefix + ".post_attention_layernorm.weight", c.hidden_size, c, o, true),
      mlp_(w, prefix + ".mlp", c, o) {
  if (c.draft.conv_kernel_size && *c.draft.conv_kernel_size) {
    const auto create = [&](const std::string& name) {
      return std::make_unique<DFlashGroupedConv>(w, prefix + name, c.hidden_size,
          *c.draft.resolve_block_size(16), *c.draft.conv_kernel_size, c.draft.conv_group_size.value(),
          at::TensorOptions().device(o.device).dtype(o.params_dtype), o.kernels);
    };
    attention_conv_ = create(".attention_conv"); mlp_conv_ = create(".mlp_conv");
  }
}
std::pair<at::Tensor, at::Tensor> DFlashDecoderLayer::forward(const at::Tensor& positions,
    at::Tensor hidden, ForwardBatch& batch, at::Tensor residual) const {
  if (!hidden.numel()) return {hidden, residual.defined() ? residual : hidden};
  if (!residual.defined()) { residual = hidden; hidden = input_layernorm_.forward(hidden); }
  else input_layernorm_.forward_residual(hidden, residual);
  at::Tensor coefficients;
  if (attention_conv_) std::tie(hidden, coefficients) = attention_conv_->prepare(hidden);
  hidden = self_attn.forward(positions, hidden, batch);
  if (attention_conv_) hidden = attention_conv_->finish(hidden, coefficients);
  post_attention_layernorm_.forward_residual(hidden, residual);
  if (mlp_conv_) std::tie(hidden, coefficients) = mlp_conv_->prepare(hidden);
  hidden = mlp_.forward(hidden);
  if (mlp_conv_) hidden = mlp_conv_->finish(hidden, coefficients);
  return {hidden, residual};
}
void DFlashDecoderLayer::set_block_size(std::int64_t size) {
  if (attention_conv_) attention_conv_->set_block_size(size);
  if (mlp_conv_) mlp_conv_->set_block_size(size);
}

DFlashDraftModel::DFlashDraftModel(const DFlashModelConfig& c, LinearOptions o)
    : kernels_(package(o)), config_(c) {
  if (c.draft.is_mla || c.draft.is_domino() || checkpoint_local_window(c.hf_config))
    throw std::invalid_argument("DFlash MLA/Domino/checkpoint-owned embedding integration is not implemented yet");
  if (o.quant_config)
    throw std::invalid_argument("DFlash draft quantization selection is not implemented yet");
  for (std::int64_t i = 0; i < c.num_layers; ++i)
    layers_.push_back(std::make_unique<DFlashDecoderLayer>(weights_, "layers." + std::to_string(i), c, i, o));
  norm_ = std::make_unique<DFlashNorm>(weights_, "norm.weight", c.hidden_size, c, o, true);
  auto target_layers = c.num_layers;
  if (c.draft.num_target_layers) target_layers = *c.draft.num_target_layers;
  else if (c.draft.target_layer_ids) {
    if (c.draft.target_layer_ids->empty()) throw std::invalid_argument("DFLASH target_layer_ids must not be empty");
    target_layers = *std::max_element(c.draft.target_layer_ids->begin(), c.draft.target_layer_ids->end()) + 1;
  }
  const auto features = c.draft.resolve_target_layer_ids(target_layers, c.num_layers).size();
  fc_ = at::empty({c.hidden_size, static_cast<std::int64_t>(features) * c.hidden_size},
      at::TensorOptions().device(o.device).dtype(o.params_dtype));
  weights_.add("fc.weight", fc_);
  hidden_norm_ = std::make_unique<DFlashNorm>(weights_, "hidden_norm.weight", c.hidden_size, c, o, false);
}
at::Tensor DFlashDraftModel::forward(const at::Tensor& positions, ForwardBatch& batch,
    const at::Tensor& input_embeds) const {
  if (!input_embeds.defined()) throw std::invalid_argument("DFlashDraftModel requires input_embeds (use the target embedding)");
  auto hidden = input_embeds;
  at::Tensor residual;
  for (const auto& layer : layers_) std::tie(hidden, residual) = layer->forward(positions, hidden, batch, residual);
  if (hidden.numel()) {
    if (residual.defined()) norm_->forward_residual(hidden, residual);
    else hidden = norm_->forward(hidden);
  }
  return hidden;
}
at::Tensor DFlashDraftModel::project_target_hidden(const at::Tensor& hidden) const {
  if (hidden.dim() != 2 || hidden.size(1) != fc_.size(1))
    throw std::invalid_argument("DFLASH target_hidden feature dim mismatch: expected [N, " + std::to_string(fc_.size(1)) + "]");
  return hidden_norm_->forward(batch_invariant::linear(hidden, fc_, &kernels_));
}
void DFlashDraftModel::set_block_size(std::int64_t size) {
  for (const auto& layer : layers_) layer->set_block_size(size);
}
void DFlashDraftModel::load_weights(TorchCheckpoint& checkpoint) {
  const std::vector<StackedParamsMapping> mapping{{"qkv_proj", "q_proj", std::string("q")},
      {"qkv_proj", "k_proj", std::string("k")}, {"qkv_proj", "v_proj", std::string("v")},
      {"gate_up_proj", "gate_proj", std::int64_t(0)}, {"gate_up_proj", "up_proj", std::int64_t(1)},
      {"fused_qkv_a_proj_with_mqa", "q_a_proj", std::int64_t(0)},
      {"fused_qkv_a_proj_with_mqa", "kv_a_proj_with_mqa", std::int64_t(1)}};
  const auto resolve = [&](std::string name) -> std::string {
    if (weights_.parameters.contains(name)) return name;
    const auto alternative = name.starts_with("model.") ? name.substr(6) : "model." + name;
    if (weights_.parameters.contains(alternative)) return alternative;
    if (name == "encoder.fc.weight") return "fc.weight";
    if (name == "encoder.output_norm_enc.weight") return "hidden_norm.weight";
    return {};
  };
  for (const auto& name : checkpoint.tensor_names()) {
    const auto unprefixed = name.starts_with("model.") ? name.substr(6) : name;
    if (!config_.draft.is_domino() && (unprefixed.starts_with("prefix_gru.") || unprefixed.starts_with("embed_proj.")))
      throw std::invalid_argument("DFLASH checkpoint contains Domino projector weights but projector_type is not domino");
    std::string resolved;
    LoadedShardId shard;
    for (const auto& map : mapping) {
      const auto pos = name.find("." + map.weight_name + ".");
      if (pos == std::string::npos) continue;
      auto mapped = name; mapped.replace(pos + 1, map.weight_name.size(), map.param_name);
      resolved = resolve(mapped);
      if (!resolved.empty()) { shard = map.shard_id; break; }
    }
    if (resolved.empty()) resolved = resolve(name);
    if (resolved.empty()) continue;  // Unexpected HF rotary caches, etc. are ignored.
    auto& parameter = *weights_.parameters.at(resolved);
    auto tensor = checkpoint.view(name);
    if (resolved == "fc.weight" && tensor.sizes() != fc_.sizes())
      throw std::invalid_argument("DFLASH fc.weight shape mismatch: context feature count does not match checkpoint");
    parameter.weight_loader(parameter, tensor, shard);
    weights_.note_loaded(resolved, shard);
  }
  // Only Domino's mandatory weights are checked. Do not impose ModelWeights'
  // generic missing-weight gate here, which would change this model's loader.
  for (auto& callback : weights_.post_load_weights) callback();
  for (auto& callback : weights_.after_loading) callback();
}

DFlash2DraftModel::DFlash2DraftModel(const DFlashModelConfig& c, LinearOptions o)
    : DFlashDraftModel(c, o), tp_size_(o.tp_group.world_size), topk_(package(o)) {
  if (!c.draft.selector_rank || !*c.draft.selector_rank)
    throw std::invalid_argument("DFlash selector draft requires dflash_config.selector_rank");
  selector_ = std::make_unique<CandidateSelector>(weights_, "candidate_selector", c.hidden_size,
      c.vocab_size, *c.draft.selector_rank, c.draft.selector_top_k.value(),
      at::TensorOptions().device(o.device).dtype(o.params_dtype), o.kernels);
}
void DFlash2DraftModel::bind_lm_head(const ParallelLMHead& head, bool quant,
    DFlashCandidateGather gather, const Bf16GemmDispatcher* gemm) {
  lm_head_ = &head; use_quant_head_ = quant; gather_ = std::move(gather); dense_gemm_ = gemm;
}
std::pair<at::Tensor, at::Tensor> DFlash2DraftModel::compute_candidates(const at::Tensor& hidden) {
  if (!lm_head_) throw std::logic_error("draft_model.lm_head unset before capture");
  auto [ids, values] = candidate_topk(hidden, *lm_head_, selector_->top_k(), topk_, tp_size_, gather_, use_quant_head_, dense_gemm_);
  return {ids, transform_dflash_unary_logits(values, config_.draft.output_multiplier, config_.draft.final_logit_softcapping)};
}
}  // namespace qvac_grid
