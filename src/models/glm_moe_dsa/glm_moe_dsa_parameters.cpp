#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_parameters.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"

#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/layers/moe/expert_partition.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"

#include <stdexcept>

namespace qvac_grid {

at::Tensor glm_moe_dsa_block_quant_dequant(const at::Tensor& weight, const at::Tensor& scale,
    std::array<std::int64_t, 2> block, at::ScalarType dtype) {
  const auto [bn, bk] = block;
  const auto n = weight.size(-2), k = weight.size(-1);
  if (scale.dim() != weight.dim() || scale.size(-2) != (n + bn - 1) / bn ||
      scale.size(-1) != (k + bk - 1) / bk)
    throw std::invalid_argument("block_quant_dequant: scale shape does not match the weight blocks");
  // x_s.repeat_interleave(bn, -2).repeat_interleave(bk, -1)[..., :n, :k]
  // without an index tensor, so meta tensors take the same path.
  auto lead = scale.sizes().vec();
  lead.pop_back(); lead.pop_back();
  auto expanded_shape = lead;
  expanded_shape.insert(expanded_shape.end(), {scale.size(-2), bn, scale.size(-1), bk});
  auto view_shape = lead;
  view_shape.insert(view_shape.end(), {scale.size(-2), 1, scale.size(-1), 1});
  auto flat_shape = lead;
  flat_shape.insert(flat_shape.end(), {scale.size(-2) * bn, scale.size(-1) * bk});
  auto repeated = scale.reshape(view_shape).expand(expanded_shape).reshape(flat_shape)
                      .narrow(-2, 0, n).narrow(-1, 0, k);
  return (weight.to(at::kFloat) * repeated).to(dtype);
}

namespace {
constexpr const char* kExpertSuffixes[] = {"w13_weight", "w13_weight_scale_inv",
                                           "w2_weight", "w2_weight_scale_inv"};
}

GlmMoeDsaParameters::GlmMoeDsaParameters(const GlmMoeDsaConfig& config, Options options)
    : config_(config), options_(std::move(options)),
      quant_(config.nvfp4_experts
                 ? std::unique_ptr<QuantizationConfig>(
                       ModelOptMixedPrecisionConfig::from_config(config.quantization_config()))
                 : std::unique_ptr<QuantizationConfig>(Fp8Config::from_config(config.quantization_config()))) {
  const auto& tp = options_.tp;
  if (tp.world_size <= 0 || tp.rank_in_group < 0 || tp.rank_in_group >= tp.world_size)
    throw std::invalid_argument("GlmMoeDsa parameters: invalid tensor parallel rank");
  if (options_.num_fused_shared_experts < 0 ||
      options_.num_fused_shared_experts > config_.n_shared_experts)
    throw std::invalid_argument("GlmMoeDsa parameters: fused shared experts exceed n_shared_experts");
  if (config_.nvfp4_experts && options_.num_fused_shared_experts && !options_.nextn)
    throw std::invalid_argument("GlmMoeDsa NVFP4 routed experts cannot take the BF16 shared expert as a "
                                "fused slot (shared-experts fusion is not implemented for ModelOpt)");
  if (options_.nextn && config_.num_nextn_predict_layers != 1)
    throw std::invalid_argument("GlmMoeDsa NEXTN parameters need one checkpoint NEXTN layer");
  config_.validate_tensor_parallel_size(tp.world_size);
  if (!options_.attn_tp) options_.attn_tp = tp;
  const auto& attn_tp = *options_.attn_tp;
  if (attn_tp.world_size <= 0 || attn_tp.rank_in_group < 0 || attn_tp.rank_in_group >= attn_tp.world_size ||
      tp.world_size % attn_tp.world_size || (!options_.dp_attention && attn_tp.world_size != tp.world_size) ||
      (options_.enable_dp_lm_head && !options_.dp_attention))
    throw std::invalid_argument("GlmMoeDsa parameters: invalid attention tensor parallel group");
  config_.validate_tensor_parallel_size(attn_tp.world_size);
  if (options_.ep_size > 1 && options_.num_fused_shared_experts)
    throw std::invalid_argument("GlmMoeDsa parameters: expert parallelism requires the unfused shared expert");
  (void)expert_partition();
  const auto hidden = config_.hidden_size;
  if (!options_.nextn) {
    for (const auto* name : {"model.embed_tokens", "lm_head"}) {
      VocabParallelOptions opts{.prefix = name, .device = options_.device, .tp_group = tp,
                                .kernels = options_.kernels};
      // DP attention: the embedding (and with --enable-dp-lm-head the head)
      // shard their vocabulary over attention TP.
      opts.use_attn_tp_group = std::string(name) == "lm_head" ? options_.enable_dp_lm_head
                                                              : options_.dp_attention;
      opts.attn_tp_group = attn_tp;
      std::unique_ptr<LinearBase> layer;
      if (std::string(name) == "lm_head")
        layer = std::make_unique<ParallelLMHead>(config_.vocab_size, hidden, opts);
      else
        layer = std::make_unique<VocabParallelEmbedding>(config_.vocab_size, hidden, opts);
      add_linear(name, std::move(layer));
    }
    add_plain("model.norm.weight", {hidden}, at::kBFloat16);
  } else {
    add_plain("model.enorm.weight", {hidden}, at::kBFloat16);
    add_plain("model.hnorm.weight", {hidden}, at::kBFloat16);
    add_plain("model.shared_head.norm.weight", {hidden}, at::kBFloat16);
    // DeepseekModelNextN.eh_proj is an unquantized nn.Linear (non-Quark).
    LinearOptions opts{.bias = false, .params_dtype = at::kBFloat16, .quant_config = nullptr,
                       .prefix = "model.eh_proj", .device = options_.device, .tp_group = tp,
                       .kernels = options_.kernels};
    add_linear("model.eh_proj", std::make_unique<ReplicatedLinear>(2 * hidden, hidden, opts));
  }
  for (const auto layer : layer_ids()) add_layer(layer);
}

std::vector<std::int64_t> GlmMoeDsaParameters::layer_ids() const {
  if (options_.nextn) return {config_.nextn_layer_id()};
  std::vector<std::int64_t> ids(config_.num_hidden_layers);
  for (std::int64_t i = 0; i < config_.num_hidden_layers; ++i) ids[i] = i;
  return ids;
}

ExpertPartition GlmMoeDsaParameters::expert_partition() const {
  return ExpertPartition(config_.n_routed_experts + options_.num_fused_shared_experts,
      ParallelTopology(options_.tp.world_size, 1, options_.ep_size), options_.tp.rank_in_group);
}

std::string GlmMoeDsaParameters::layer_prefix(std::int64_t layer) const {
  if (options_.nextn) {
    if (layer != config_.nextn_layer_id()) throw std::out_of_range("GlmMoeDsa NEXTN has one layer");
    return "model.decoder";
  }
  if (layer < 0 || layer >= config_.num_hidden_layers) throw std::out_of_range("GlmMoeDsa layer");
  return "model.layers." + std::to_string(layer);
}

bool GlmMoeDsaParameters::owns_indexer(std::int64_t layer) const {
  // DeepseekV2AttentionMLA: `if not self.skip_topk or is_nextn`.
  return options_.nextn || !config_.skips_topk(layer);
}

void GlmMoeDsaParameters::add_plain(const std::string& name, std::vector<std::int64_t> shape,
                                    at::ScalarType dtype) {
  auto& tensor = tensors_[name];
  tensor = at::empty(shape, at::TensorOptions().device(options_.device).dtype(dtype));
  weights_.add(name, tensor);
}

void GlmMoeDsaParameters::add_linear(const std::string& name, std::unique_ptr<LinearBase> layer) {
  weights_.add(*layer, name);
  linears_.emplace(name, std::move(layer));
}

void GlmMoeDsaParameters::add_layer(std::int64_t layer) {
  const auto prefix = layer_prefix(layer);
  const auto attn = prefix + ".self_attn";
  const auto& c = config_;
  const auto& tp = options_.tp;
  const auto hidden = c.hidden_size;
  const auto linear = [&](const std::string& name, std::int64_t in, std::int64_t out, char kind,
                          bool quantized = true, std::vector<std::int64_t> merged = {},
                          bool attention = false) {
    LinearOptions opts{.bias = false, .params_dtype = at::kBFloat16,
                       .quant_config = quantized ? quant_.get() : nullptr, .prefix = name,
                       .device = options_.device, .tp_group = attention ? *options_.attn_tp : tp,
                       .kernels = options_.kernels, .tuning = options_.tuning.get()};
    std::unique_ptr<LinearBase> module;
    if (kind == 'r') module = std::make_unique<RowParallelLinear>(in, out, opts, true, false);
    else if (kind == 'c') module = std::make_unique<ColumnParallelLinear>(in, out, opts);
    else if (kind == 'm') module = std::make_unique<MergedColumnParallelLinear>(in, merged, opts);
    else module = std::make_unique<ReplicatedLinear>(in, out, opts);
    add_linear(name, std::move(module));
  };
  add_plain(prefix + ".input_layernorm.weight", {hidden}, at::kBFloat16);
  add_plain(prefix + ".post_attention_layernorm.weight", {hidden}, at::kBFloat16);
  // DeepseekV2AttentionMLA with q_lora_rank.
  linear(attn + ".fused_qkv_a_proj_with_mqa", hidden,
         c.q_lora_rank + c.kv_lora_rank + c.qk_rope_head_dim, 'p');
  add_plain(attn + ".q_a_layernorm.weight", {c.q_lora_rank}, at::kBFloat16);
  add_plain(attn + ".kv_a_layernorm.weight", {c.kv_lora_rank}, at::kBFloat16);
  // tp_rank/tp_size = attn_tp_rank/attn_tp_size (equal to TP without DP).
  linear(attn + ".q_b_proj", c.q_lora_rank, c.num_attention_heads * c.qk_head_dim(), 'c', true, {}, true);
  linear(attn + ".kv_b_proj", c.kv_lora_rank,
         c.num_attention_heads * (c.qk_nope_head_dim + c.v_head_dim), 'c', true, {}, true);
  linear(attn + ".o_proj", c.num_attention_heads * c.v_head_dim, hidden, 'r', true, {}, true);
  if (owns_indexer(layer)) {
    // The indexer's wk and weights_proj, fused into one BF16 replicated linear.
    const auto indexer = attn + ".indexer";
    linear(indexer + ".wq_b", c.q_lora_rank, c.index_n_heads * c.index_head_dim, 'p');
    linear(indexer + ".wk_weights_proj", hidden, c.index_head_dim + c.index_n_heads, 'p', false);
    // LayerNorm(head_dim, dtype=torch.float32).
    add_plain(indexer + ".k_norm.weight", {c.index_head_dim}, at::kFloat);
    add_plain(indexer + ".k_norm.bias", {c.index_head_dim}, at::kFloat);
  }
  const auto mlp = prefix + ".mlp";
  if (!c.is_sparse_layer(layer)) {
    linear(mlp + ".gate_up_proj", hidden, 0, 'm', true, {c.intermediate_size, c.intermediate_size});
    linear(mlp + ".down_proj", c.intermediate_size, hidden, 'r');
    return;
  }
  // MoEGate: BF16 weight (router_fp32 unset), FP32 noaux_tc correction bias.
  add_plain(mlp + ".gate.weight", {c.n_routed_experts, hidden}, at::kBFloat16);
  add_plain(mlp + ".gate.e_score_correction_bias", {c.n_routed_experts}, at::kFloat);
  const auto fused = options_.num_fused_shared_experts;
  if (c.n_shared_experts && !fused) {
    const auto inter = c.moe_intermediate_size * c.n_shared_experts;
    // Local shared experts load over attention TP (one rank: full weights).
    const bool local = local_shared_experts();
    linear(mlp + ".shared_experts.gate_up_proj", hidden, 0, 'm', true, {inter, inter}, local);
    linear(mlp + ".shared_experts.down_proj", inter, hidden, 'r', true, {}, local);
  }
  const auto partition = expert_partition();
  if (c.nvfp4_experts) {
    add_nvfp4_experts(mlp, partition);
    return;
  }
  // FusedMoE storage, [local experts, out, in] with fp32 block scales.
  const auto experts = partition.count;
  const auto inter = c.moe_intermediate_size / partition.tp_size;
  const auto [bn, bk] = c.weight_block_size;
  const auto blocks = [](std::int64_t v, std::int64_t b) { return (v + b - 1) / b; };
  const std::vector<std::vector<std::int64_t>> shapes{
      {experts, 2 * inter, hidden}, {experts, blocks(2 * inter, bn), blocks(hidden, bk)},
      {experts, hidden, inter}, {experts, blocks(hidden, bn), blocks(inter, bk)}};
  for (std::size_t i = 0; i < 4; ++i) {
    const auto name = mlp + ".experts." + kExpertSuffixes[i];
    auto& tensor = tensors_[name];
    tensor = at::empty(shapes[i], at::TensorOptions().device(options_.device)
                                      .dtype(i % 2 ? at::kFloat : at::kFloat8_e4m3fn));
    FusedMoE::register_expert_parameter(weights_, name, tensor, partition.first, partition.tp_rank,
                                        partition.tp_size, options_.moe_runner_backend == "flashinfer_trtllm");
  }
}

void GlmMoeDsaParameters::add_nvfp4_experts(const std::string& mlp, const ExpertPartition& partition) {
  const auto& c = config_;
  const auto experts = partition.count, hidden = c.hidden_size;
  const auto inter = c.moe_intermediate_size / partition.tp_size;
  const bool trtllm = options_.moe_runner_backend == "flashinfer_trtllm";
  const auto add = [&](const std::string& suffix, std::vector<std::int64_t> shape, at::ScalarType dtype,
                       std::int64_t first, bool reverse) {
    const auto name = mlp + ".experts." + suffix;
    auto& tensor = tensors_[name];
    tensor = at::empty(shape, at::TensorOptions().device(options_.device).dtype(dtype));
    FusedMoE::register_expert_parameter(weights_, name, tensor, first, partition.tp_rank,
                                        partition.tp_size, reverse);
  };
  if (options_.nextn) {
    // The NEXTN layer is outside the checkpoint's quantized layers: BF16
    // experts, [up; gate] rows for TRT-LLM as the block-FP8 ones.
    add("w13_weight", {experts, 2 * inter, hidden}, at::kBFloat16, partition.first, trtllm);
    add("w2_weight", {experts, hidden, inter}, at::kBFloat16, partition.first, false);
    return;
  }
  // ModelOpt NVFP4: packed e2m1 values, FP8 scales per 16 elements, a global
  // scale per projection and a per-tensor input scale. Weights and block
  // scales load [up; gate] for TRT-LLM; the per-tensor scales stay [gate, up].
  add("w13_weight", {experts, 2 * inter, hidden / 2}, at::kByte, partition.first, trtllm);
  add("w13_weight_scale", {experts, 2 * inter, hidden / 16}, at::kFloat8_e4m3fn, partition.first, trtllm);
  add("w13_weight_scale_2", {experts, 2}, at::kFloat, partition.first, false);
  add("w2_weight", {experts, hidden, inter / 2}, at::kByte, partition.first, false);
  add("w2_weight_scale", {experts, hidden, inter / 16}, at::kFloat8_e4m3fn, partition.first, false);
  add("w2_weight_scale_2", {experts}, at::kFloat, partition.first, false);
  // Input scales of every expert: each rank reduces the same maximum, so rows
  // quantize as with all experts local.
  add("w13_input_scale", {partition.total, 2}, at::kFloat, 0, false);
  add("w2_input_scale", {partition.total}, at::kFloat, 0, false);
}

GlmMoeDsaParameters::LoadReport GlmMoeDsaParameters::load(TorchCheckpoint& checkpoint) {
  return load([&](const Visit& visit) {
    for (const auto& name : checkpoint.tensor_names())
      visit(name, [&checkpoint, name] { return checkpoint.view(name); });
  });
}

GlmMoeDsaParameters::LoadReport GlmMoeDsaParameters::load(
    const std::function<void(const Visit&)>& sources) {
  using Kind = GlmMoeDsaWeightRoute::Kind;
  if (loaded_) throw std::logic_error("GlmMoeDsa parameters are already loaded");
  const GlmMoeDsaMappingOptions mapping{config_.num_hidden_layers, config_.n_routed_experts,
                                        options_.num_fused_shared_experts, options_.nextn};
  LoadReport report;
  const auto partition = expert_partition();
  const auto expert_first = partition.first, expert_count = partition.count;
  std::set<std::string> loaded;
  // Pairs that load once every part has arrived (checkpoint order is free).
  std::map<std::string, std::map<std::string, at::Tensor>> pending;
  const auto load_into = [&](const std::string& name, const at::Tensor& value,
                             const LoadedShardId& shard) {
    const auto found = weights_.parameters.find(name);
    if (found == weights_.parameters.end())
      throw std::runtime_error("GlmMoeDsa checkpoint tensor has no parameter: " + name);
    found->second->weight_loader(*found->second, value, shard);
    weights_.note_loaded(name, shard);
    loaded.insert(name);
  };
  sources([&](const std::string& checkpoint_name, const std::function<at::Tensor()>& get) {
    const auto route = glm_moe_dsa_weight_route(checkpoint_name, mapping);
    switch (route.kind) {
      case Kind::Skip:
        ++report.skipped[route.reason];
        return;
      case Kind::Direct: {
        if (!weights_.parameters.contains(route.parameter))
          throw std::runtime_error("GlmMoeDsa checkpoint tensor has no parameter: " + checkpoint_name);
        load_into(route.parameter, get(), std::monostate{});
        break;
      }
      case Kind::Stacked:
        load_into(route.parameter, get(), route.shard);
        break;
      case Kind::Expert: {
        // Another expert rank owns this expert (input scales load for every
        // expert; see add_nvfp4_experts).
        if ((route.expert < expert_first || route.expert >= expert_first + expert_count) &&
            !route.parameter.ends_with("_input_scale")) {
          ++report.skipped["expert of another expert-parallel rank"];
          return;
        }
        if (!weights_.expert_weight_loaders.contains(route.parameter))
          throw std::runtime_error("GlmMoeDsa expert tensor has no FusedMoE parameter: " + checkpoint_name);
        weights_.expert_weight_loaders.at(route.parameter)(
            *weights_.parameters.at(route.parameter), get(), route.expert_shard, route.expert);
        weights_.note_loaded(route.parameter, std::to_string(route.expert) + ":" + route.expert_shard);
        loaded.insert(route.parameter);
        break;
      }
      case Kind::FusedQkvA: {
        auto& parts = pending[route.parameter];
        if (!parts.emplace(route.part, get()).second)
          throw std::runtime_error("GlmMoeDsa duplicate fused_qkv_a part: " + checkpoint_name);
        if (parts.size() == 2) {
          load_into(route.parameter, at::cat({parts.at("q"), parts.at("kv")}, 0), std::monostate{});
          pending.erase(route.parameter);
        }
        break;
      }
      case Kind::FusedIndexerWk: {
        auto& parts = pending[route.parameter];
        if (!parts.emplace(route.part, get()).second)
          throw std::runtime_error("GlmMoeDsa duplicate indexer part: " + checkpoint_name);
        // wk_scale only accompanies a block-FP8 wk.
        const bool complete = parts.contains("wk") && parts.contains("weights_proj") &&
            (parts.contains("wk_scale") || parts.at("wk").scalar_type() != at::kFloat8_e4m3fn);
        if (complete) {
          const auto found = weights_.parameters.find(route.parameter);
          if (found == weights_.parameters.end())
            throw std::runtime_error("GlmMoeDsa indexer tensor on a layer without an indexer: " +
                                     checkpoint_name);
          auto& fused = found->second->data;
          const auto& wk = parts.at("wk");
          const auto& projection = parts.at("weights_proj");
          if (wk.size(0) + projection.size(0) != fused.size(0) || wk.size(1) != fused.size(1) ||
              projection.size(1) != fused.size(1))
            throw std::runtime_error("GlmMoeDsa indexer wk/weights_proj shape mismatch: " + route.parameter);
          // _load_fused_indexer_wk: dequantized wk on top, weights_proj below.
          const auto dense = wk.scalar_type() == at::kFloat8_e4m3fn
              ? glm_moe_dsa_block_quant_dequant(wk, parts.at("wk_scale"), config_.weight_block_size,
                                                at::kBFloat16)
              : wk;
          fused.narrow(0, 0, wk.size(0)).copy_(dense);
          fused.narrow(0, wk.size(0), projection.size(0)).copy_(projection);
          weights_.note_loaded(route.parameter, std::monostate{});
          loaded.insert(route.parameter);
          pending.erase(route.parameter);
        }
        break;
      }
    }
    ++report.routed;
  });
  if (!pending.empty())
    throw std::runtime_error("GlmMoeDsa checkpoint has an incomplete fused tensor: " +
                             pending.begin()->first);
  weights_.post_load_weights.push_back([this] { post_load(); });
  // Without a kernel package (the CPU audit) the quant methods cannot
  // process weights; the checkpoint contract above is still complete.
  if (!options_.kernels) weights_.after_loading.clear();
  weights_.finish(loaded);
  loaded_ = true;
  return report;
}

void GlmMoeDsaParameters::post_load() {
  // DeepseekV2WeightLoaderMixin.post_load_weights on CUDA with [128, 128]
  // blocks (not DeepGEMM BMM): block_quant_dequant to BF16, then split per
  // head. Runs before process_weights_after_loading, so the original fp32
  // scales are read (no UE8M0 inverse transform is needed).
  const auto& c = config_;
  const auto heads = c.num_attention_heads / options_.attn_tp->world_size;
  for (const auto layer : layer_ids()) {
    const auto& kv_b = linear(layer_prefix(layer) + ".self_attn.kv_b_proj");
    auto w = kv_b.param("weight").data;
    if (w.scalar_type() == at::kFloat8_e4m3fn)
      w = glm_moe_dsa_block_quant_dequant(w, kv_b.param("weight_scale_inv").data,
                                          c.weight_block_size, at::kBFloat16);
    auto split = w.unflatten(0, {heads, c.qk_nope_head_dim + c.v_head_dim});
    auto w_kc = split.narrow(1, 0, c.qk_nope_head_dim);
    auto w_vc = split.narrow(1, c.qk_nope_head_dim, c.v_head_dim);
    w_kc_[layer] = w_kc.transpose(1, 2).contiguous().transpose(1, 2);
    w_vc_[layer] = w_vc.contiguous().transpose(1, 2);
  }
}

LinearBase& GlmMoeDsaParameters::linear(const std::string& name) const {
  const auto found = linears_.find(name);
  if (found == linears_.end()) throw std::out_of_range("GlmMoeDsa has no linear " + name);
  return *found->second;
}

const at::Tensor& GlmMoeDsaParameters::tensor(const std::string& name) const {
  const auto found = weights_.parameters.find(name);
  if (found == weights_.parameters.end()) throw std::out_of_range("GlmMoeDsa has no parameter " + name);
  return found->second->data;
}

at::Tensor GlmMoeDsaParameters::take(const std::string& name) {
  auto& data = weights_.parameters.at(name)->data;
  if (!data.defined()) throw std::logic_error("GlmMoeDsa parameter was already consumed: " + name);
  tensors_.erase(name);
  return std::exchange(data, at::Tensor());
}

}  // namespace qvac_grid
