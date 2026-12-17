#include "qvac_grid/models/glm5_next/glm5_next_nextn.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/models/glm5_next/glm5_next_model.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/layers/moe/unquantized.h"
#include "qvac_grid/layers/moe/expert_partition.h"
#include "qvac_grid/layers/moe/topk_triton.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/kernels/kernel_backend_defaults.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>

namespace qvac_grid {
Glm5NextNextNBoundary::Glm5NextNextNBoundary(ModelWeights& weights,
    const Glm5NextConfig& config, const PackageKernels& kernels, const at::Device& device,
    bool with_residual)
    : eps_(config.text_config().object().at("rms_norm_eps").number()), kernels_(&kernels) {
  const auto hidden = config.integer("hidden_size");
  if (!device.is_cuda() || hidden <= 256 || hidden > 8192 || hidden % 256)
    throw std::invalid_argument("GLM NEXTN fused EH norm requires CUDA and hidden size in (256,8192] divisible by 256");
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()));
  // Match the packaged fused EH norm specialization; absence is an explicit
  // package error, never a replacement normalization implementation.
  fused_eh_norm_ = kernels.tvm_function("sgl_kernel_jit_fused_eh_norm_" +
      std::to_string(hidden) + "_" + (major >= 9 ? "true" : "false") + "_bf16_t", "fused_eh_norm");
  const auto options = at::TensorOptions().device(device).dtype(at::kBFloat16);
  enorm_ = at::empty({hidden}, options); hnorm_ = at::empty({hidden}, options);
  weights.add("model.enorm.weight", enorm_); weights.add("model.hnorm.weight", hnorm_);
  // ModelOpt FP4 is discarded for the entire draft decoder. Its eh_proj is an
  // ordinary unquantized linear (batch-invariant under
  // --enable-deterministic-inference), never the UnquantizedLinearMethod BF16
  // GEMM backend (--bf16-gemm-backend).
  eh_proj_ = at::empty({hidden, 2 * hidden}, options);
  weights.add("model.eh_proj.weight", eh_proj_);
  norm_ = std::make_unique<RMSNorm>(weights, "model.shared_head.norm.weight",
      hidden, eps_, kernels, device, with_residual);
}
at::Tensor Glm5NextNextNBoundary::fuse_inputs(const at::Tensor& embedding,
    const at::Tensor& previous) const {
  if (embedding.dim() != 2 || embedding.size(1) != enorm_.numel() ||
      embedding.sizes() != previous.sizes() || !embedding.is_contiguous() ||
      !previous.is_contiguous() || embedding.device() != enorm_.device() ||
      previous.device() != embedding.device() || embedding.scalar_type() != at::kBFloat16 ||
      previous.scalar_type() != at::kBFloat16)
    throw std::invalid_argument("GLM NEXTN requires matching contiguous BF16 embedding/target hidden rows");
  auto fused = at::empty({embedding.size(0), 2 * embedding.size(1)}, embedding.options());
  if (embedding.size(0))
    tvm_ffi_call(fused_eh_norm_, embedding.device(), embedding, previous, enorm_, hnorm_, fused, eps_);
  return fused;
}
at::Tensor Glm5NextNextNBoundary::project_inputs(const at::Tensor& fused) const {
  if (fused.dim() != 2 || fused.size(1) != 2 * enorm_.numel() || !fused.is_contiguous() ||
      fused.scalar_type() != at::kBFloat16 || fused.device() != enorm_.device())
    throw std::invalid_argument("GLM NEXTN projection requires contiguous BF16 fused EH rows");
  return batch_invariant::linear(fused, eh_proj_, kernels_);
}
at::Tensor Glm5NextNextNBoundary::prepare_inputs(const at::Tensor& embedding,
    const at::Tensor& previous) const {
  return project_inputs(fuse_inputs(embedding, previous));
}
at::Tensor Glm5NextNextNBoundary::normalize_output(const at::Tensor& hidden) const {
  return norm_->forward(hidden);
}
void Glm5NextNextNBoundary::normalize_output(at::Tensor& hidden, at::Tensor& residual) const {
  norm_->forward_residual(hidden,residual);
}

Glm5NextNextNMoE::Glm5NextNextNMoE(ModelWeights& weights, const Glm5NextConfig& config,
    PackageKernels& kernels, const at::Device& device, int64_t rank, int64_t tp,
    Glm5NextNextNMoeBackends backends, std::optional<c10::cuda::CUDAStream> alt_stream)
    : alt_stream_(alt_stream), gate_(weights,"model.decoder.mlp.gate",config.integer("hidden_size"),
          config.integer("n_routed_experts"),
          config.text_config().object().contains("router_fp32") &&
              config.text_config().object().at("router_fp32").boolean() ? at::kFloat : at::kBFloat16,
          device,kernels) {
  config.validate_tensor_parallel_size(tp);
  const auto& c = config.text_config().object();
  if (rank < 0 || rank >= tp || c.at("topk_method").string() != "noaux_tc" ||
      c.at("scoring_func").string() != "sigmoid" || config.integer("n_group") != 1 ||
      config.integer("topk_group") != 1 || config.integer("n_shared_experts") > 1 ||
      c.at("swiglu_limit").is_null())
    throw std::invalid_argument("GLM NEXTN MoE requires single-group sigmoid routing and supported fused shared slots");
  // get_num_fused_shared_experts(): resolved once for this model's loader.
  const auto shared = !backends.enable_shared_expert_fusion ||
      moe_runner_disables_shared_expert_fusion(backends.target)
      ? 0 : config.integer("n_shared_experts");
  fused_shared_ = shared;
  const std::string prefix = "model.decoder.mlp";
  if (!shared && config.integer("n_shared_experts")) {
    // The NEXTN block is checkpoint-declared unquantized (quant_config None).
    tuning_ = std::make_unique<AutotuneTable>(
        kernels.data("tuning"), std::vector<int>{static_cast<int>(device.index())});
    shared_experts_ = std::make_unique<DenseGatedMlp>(weights, nullptr, prefix + ".shared_experts",
        config.integer("hidden_size"),
        config.integer("moe_intermediate_size") * config.integer("n_shared_experts"),
        false, kernels, *tuning_, device, rank, tp, c.at("swiglu_limit").number());
  }
  const bool trtllm = UnquantizedFusedMoEMethod::uses_flashinfer_trtllm(backends.draft);
  MoeRunnerConfig runner;
  const auto ep_size = backends.ep_size;
  if (ep_size > 1 && (trtllm || shared))
    throw std::invalid_argument("GLM NEXTN expert parallelism requires Triton and a separate shared expert");
  const ExpertPartition partition(config.integer("n_routed_experts") + shared,
      ParallelTopology(tp, 1, ep_size), rank);
  runner.num_experts = partition.total;
  runner.num_local_experts = partition.count;
  runner.top_k = config.integer("num_experts_per_tok") + shared;
  runner.hidden_size = config.integer("hidden_size");
  runner.intermediate_size_per_partition = config.integer("moe_intermediate_size") / partition.tp_size;
  runner.num_fused_shared_experts = shared;
  runner.routing_method_type = c.contains("routing_method_type")
      ? c.at("routing_method_type").integer() : 2;  // DeepSeekV3.
  runner.swiglu_limit = c.at("swiglu_limit").number();
  runner.routed_scaling_factor = c.at("routed_scaling_factor").number();
  // The shared expert can still be reading the input on its own stream
  // when Triton reduces the routed output on the capture stream.
  runner.inplace = !trtllm && !(alt_stream_ && shared_experts_);
  TopKConfig routing;
  routing.top_k = runner.top_k; routing.scoring_func = "sigmoid";
  routing.use_grouped_topk = true;
  routing.num_expert_group = config.integer("n_group"); routing.topk_group = config.integer("topk_group");
  routing.renormalize = c.at("norm_topk_prob").boolean();
  routing.shared_experts.num_fused_shared_experts = shared;
  routing.correction_bias = gate_.e_score_correction_bias;
  routing.routed_scaling_factor = runner.routed_scaling_factor;
  // TRT-LLM routes carry the scale; the Triton runner scales in its sum.
  routing.apply_routed_scaling_factor_on_output = trtllm;
  MoeMethodConfig binding;
  binding.runner_backend = backends.draft;
  binding.kernels = &kernels; binding.device = device;
  // The draft takes no quant config for modelopt_fp4 (the only method a GLM
  // target accepts), so the routed experts are BF16 whatever the checkpoint's
  // exclusion list names (it may omit the mapped model.decoder*).
  experts_ = std::make_unique<FusedMoE>(runner, nullptr, prefix + ".experts", std::move(binding), partition.mapping(device));
  // The quant method owns the route format (Bypassed for fused TRT-LLM routing).
  routing.output_format = experts_->topk_output_format();
  topk_ = std::make_unique<TopK>(routing,kernels,device);
  // FusedMoE.weight_loader swaps w1/w3 for unquantized TRT-LLM experts
  // ([up; gate], the gated-activation GEMM's operand order).
  FusedMoE::register_expert_parameter(weights,prefix+".experts.w13_weight",experts_->w13_weight,
      partition.first, partition.tp_rank, partition.tp_size,trtllm);
  FusedMoE::register_expert_parameter(weights,prefix+".experts.w2_weight",experts_->w2_weight,
      partition.first, partition.tp_rank, partition.tp_size);
  for (auto mapping : FusedMoE::make_expert_params_mapping("gate_proj","down_proj","up_proj",runner.num_experts)) {
    mapping.param_name = prefix+"."+mapping.param_name;
    mapping.weight_name = prefix+"."+mapping.weight_name;
    weights.expert_params_mapping.push_back(std::move(mapping));
  }
  weights.after_loading.push_back([this, &weights, prefix] {
    experts_->process_weights_after_loading();
    // Post-load layouts (TRT-LLM block layout) replace the parameter storage.
    for (auto [suffix, tensor] : std::vector<std::pair<std::string, at::Tensor*>>{
        {"w13_weight", &experts_->w13_weight}, {"w2_weight", &experts_->w2_weight}})
      weights.parameters.at(prefix + ".experts." + suffix)->data = *tensor;
  });
}
StandardTopKOutput Glm5NextNextNMoE::route(const at::Tensor& input) const {
  return topk_->forward(input,gate_.forward(input));
}
at::Tensor Glm5NextNextNMoE::forward(const at::Tensor& input) {
  // Dual stream while capturing an ordinary graph with a separate shared
  // expert, else forward_normal (shared branch first).
  if (alt_stream_ && shared_experts_ && input.size(0) > 0 && get_is_capture_mode() &&
      !BreakableCudaGraph::active())
    return forward_normal_dual_stream(input);
  auto shared = shared_experts_ ? shared_experts_->forward(input) : at::Tensor();
  auto output = experts_->forward(input,topk_->forward_output(input,gate_.forward(input)));
  return shared.defined() ? output + shared : output;
}
at::Tensor Glm5NextNextNMoE::forward_normal_dual_stream(const at::Tensor& x) {
  // Router and routed experts on the main stream, the shared expert on the
  // alt stream, joined before the sum (or the deferred finalize).
  const auto current = c10::cuda::getCurrentCUDAStream(x.device().index());
  at::cuda::CUDAEvent fork;
  fork.record(current);
  fork.block(*alt_stream_);
  auto topk = topk_->forward_output(x, gate_.forward(x));
  // SGLANG_MOE_DEFERRED_FINALIZE_MAX_TOKENS default.
  constexpr int64_t kDeferredFinalizeMaxTokens = 192;
  const bool deferred = std::holds_alternative<BypassedTopKOutput>(topk) &&
      experts_->supports_deferred_finalize() && x.size(0) <= kDeferredFinalizeMaxTokens;
  DeferredFinalizeOutput unfinalized;
  at::Tensor routed;
  if (deferred) unfinalized = experts_->forward_deferred_finalize(x, topk);
  else routed = experts_->forward(x, topk);
  at::Tensor shared;
  {
    c10::cuda::CUDAStreamGuard guard(*alt_stream_);
    shared = shared_experts_->forward(x);
  }
  at::cuda::CUDAEvent join;
  join.record(*alt_stream_);
  join.block(current);
  return deferred ? experts_->finalize_deferred(unfinalized, shared) : routed + shared;
}
Glm5NextNextNDecoder::Glm5NextNextNDecoder(ModelWeights& weights,const Glm5NextConfig& config,
    PackageKernels& kernels,const at::Device& device,int64_t rank,int64_t tp,
    Branch attention,Branch reduce_attention,Branch reduce_ffn,
    Glm5NextNextNMoeBackends backends,std::optional<c10::cuda::CUDAStream> alt_stream)
    : input_norm_(weights,"model.decoder.input_layernorm.weight",config.integer("hidden_size"),
          config.text_config().object().at("rms_norm_eps").number(),kernels,device),
      post_attention_norm_(weights,"model.decoder.post_attention_layernorm.weight",config.integer("hidden_size"),
          config.text_config().object().at("rms_norm_eps").number(),kernels,device,true),
      moe_(weights,config,kernels,device,rank,tp,std::move(backends),alt_stream),
      attention_(std::move(attention)),
      reduce_attention_(std::move(reduce_attention)),reduce_ffn_(std::move(reduce_ffn)) {
  if (!attention_ || !reduce_attention_ || !reduce_ffn_)
    throw std::invalid_argument("GLM NEXTN decoder requires attention and TP reductions");
}
Glm5NextNextNDecoderOutput Glm5NextNextNDecoder::forward(const at::Tensor& projected) {
  auto residual = projected;
  auto attention = reduce_attention_(attention_(input_norm_.forward(projected)));
  post_attention_norm_.forward_residual(attention,residual);
  return {reduce_ffn_(moe_.forward(attention)),residual};
}
void Glm5NextNextNDecoder::bind_stages(layer_boundary::LayerStack& stack, bool next_sparse,
    std::shared_ptr<NcclGroup> attn_tp) {
  using namespace layer_boundary;
  const auto norm = [](const RMSNorm& layer) -> ReadNorm {
    return [&layer](at::Tensor h, at::Tensor residual, const ReadOptions&) -> ReadResult {
      if (!residual.defined()) return {layer.forward(h), h};
      layer.forward_residual(h, residual);
      return {h, residual};
    };
  };
  auto attention = attention_declaration();
  auto ffn = ffn_declaration();
  attention.update = ffn.update = plain_add(std::move(attn_tp));
  ffn.sparse = true;
  auto stages = stack.append_stages({
      {declare_attn(attention), norm(input_norm_), {}},
      {declare_ffn(ffn, next_sparse), norm(post_attention_norm_), {}}});
  attn_stage_ = stages.front();
  ffn_stage_ = stages.back();
}

layer_boundary::LayerOutput Glm5NextNextNDecoder::forward(const at::Tensor& projected,
    ForwardBatch& batch) {
  auto input = std::get<at::Tensor>(attn_stage_->prepare(projected, batch));
  auto contribution = attn_stage_->finish(attention_(input), batch);
  input = std::get<at::Tensor>(ffn_stage_->prepare(contribution, batch));
  return ffn_stage_->finish(moe_.forward(input), batch);
}

Glm5NextNextNModel::Glm5NextNextNModel(ModelWeights& weights, const Glm5NextConfig& config,
    PackageKernels& kernels, const at::Device& device, LinearParallelGroup parallel,
    std::shared_ptr<DSATokenToKVPool> pool, std::shared_ptr<TopkV2Ops> topk,
    Glm5NextNextNDecoder::Branch reduce_attention, Glm5NextNextNDecoder::Branch reduce_ffn,
    Glm5NextNextNMoeBackends backends, const std::optional<DpAttentionLogitsContext>& dp)
    : alt_stream_(c10::cuda::getStreamFromPool(false, device.index())), pool_(std::move(pool)), topk_(std::move(topk)), dp_enabled_(dp.has_value()), boundary_(weights,config,kernels,device,true),
      attention_(weights,config,nullptr,"model.decoder.self_attn",0,kernels,device,
          dp ? LinearParallelGroup{dp->attn_tp_group->rank(), dp->attn_tp_group->world_size()} : parallel,true),
      decoder_(weights,config,kernels,device,parallel.rank_in_group,parallel.world_size,
          [this](const at::Tensor& x) {
            return attention_.forward(x,*batch_,*pool_,*topk_,carried_topk_);
          },std::move(reduce_attention),std::move(reduce_ffn),std::move(backends),alt_stream_) {
  if (dp) {
    auto stack = glm5_next_layer_stack(dp->config, dp->tp_group, dp->attn_tp_group, kernels,
        dp->row_transport);
    decoder_.bind_stages(stack, config.is_sparse_layer(1), dp->attn_tp_group);
    stack.close();
  }
  if (!topk_) throw std::invalid_argument("GLM NEXTN module requires top-k operations");
  if (pool_) bind_pool(pool_);
}
void Glm5NextNextNModel::bind_pool(std::shared_ptr<DSATokenToKVPool> pool) {
  if (batch_) throw std::logic_error("GLM NEXTN cannot rebind its pool during a forward");
  if (!pool || pool->descriptor().layer_ids != std::vector<std::int64_t>{0})
    throw std::invalid_argument("GLM NEXTN module requires its single-layer draft pool");
  pool_ = std::move(pool);
}
Glm5NextNextNOutput Glm5NextNextNModel::forward(const at::Tensor& embedding,
    const at::Tensor& previous, ForwardBatch& batch, const at::Tensor& carried) {
  if (!pool_) throw std::logic_error("GLM NEXTN forward before profiled pool binding");
  if (batch_) throw std::logic_error("GLM NEXTN module does not support reentrant forwards");
  batch_ = &batch; carried_topk_ = carried;
  try {
    if (dp_enabled_) {
      using namespace layer_boundary;
      residual_batch::start(batch);
      auto projected = embedding.size(0) ? boundary_.prepare_inputs(embedding, previous) : embedding;
      auto contribution = decoder_.forward(projected, batch);
      auto hidden = residual_batch::final_norm(contribution, batch,
          [this](at::Tensor h, at::Tensor r) {
            if (r.defined()) boundary_.normalize_output(h, r);
            else h = boundary_.normalize_output(h);
            return std::pair{h, r};
          }, {}, {}, true);
      batch_ = nullptr;
      return {hidden, carried_topk_};
    }
    auto result = decoder_.forward(boundary_.prepare_inputs(embedding,previous));
    boundary_.normalize_output(result.hidden,result.residual);
    batch_ = nullptr;
    return {result.hidden,carried_topk_};
  } catch (...) {
    if (dp_enabled_) layer_boundary::residual_batch::clear(batch);
    batch_ = nullptr;
    throw;
  }
}
}  // namespace qvac_grid
