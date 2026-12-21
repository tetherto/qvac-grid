#include "qvac_grid/models/deepseek_v41/deepseek_v41_decoder_layer.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_local_shared.h"
#include <algorithm>
#include <array>
#include <optional>
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/layers/moe/mxfp4_expert_reshard.h"
#include "qvac_grid/layers/moe/adaptive_expert_layout.h"
#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/observability/memory_trace.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_stream_pool.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include "qvac_grid/distributed/custom_all_reduce_v2.h"
#include "qvac_grid/layers/quantization/mxfp8_quantize.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
namespace qvac_grid {
std::shared_ptr<const DeepseekV41FusedMoePost> DeepseekV41FusedMoePost::make(
    const PackageKernels& kernels, CustomAllReduceV2* comm, std::int64_t world_size,
    std::int64_t hidden, std::int64_t top_k, std::int64_t hc_mult) {
  // The fused kernel is specialized on world size, width, top-k, cluster size,
  // PDL and FP32 expert weights; with HC=4 it exists for this width only. It
  // needs a push plane with one local rank and a TVM FFI build.
  if(!comm || hc_mult!=4 || hidden!=5120 || !comm->supports_moe_finalize_mhc_post())return nullptr;
  const auto cluster=hidden%1024==0 && hidden<=8192 ? hidden/1024 : 0;
  if(!cluster)return nullptr;
  const auto id="moe_finalize_all_reduce_mhc_post_"+std::to_string(world_size)+"_"+
      std::to_string(hidden)+"_"+std::to_string(top_k)+"_"+std::to_string(cluster)+"_true_fp32_t_true";
  const auto module=kernels.find_jit_module(id);
  if(module.empty())return nullptr;
  auto post=std::make_shared<DeepseekV41FusedMoePost>(*comm,
      reinterpret_cast<void*>(kernels.tvm_function(module,"run")),hidden,top_k);
  const auto quant=kernels.find_jit_module("moe_finalize_all_reduce_mhc_post_combine_norm_quant_"+
      std::to_string(world_size)+"_"+std::to_string(hidden)+"_"+std::to_string(top_k)+"_"+
      std::to_string(cluster)+"_true_fp32_t_true_true");
  if(!quant.empty())post->bind_quant_kernel(reinterpret_cast<void*>(kernels.tvm_function(quant,"run")));
  return post;
}
DeepseekV41FusedMoePost::DeepseekV41FusedMoePost(CustomAllReduceV2& comm,void* kernel,
    std::int64_t hidden,std::int64_t top_k):comm_(&comm),kernel_(kernel),hidden_(hidden),top_k_(top_k) {}
bool DeepseekV41FusedMoePost::can_fuse(std::int64_t rows) const {
  return rows>0 && rows<=384 && rows*hidden_*2<=comm_->max_push_size();
}
at::Tensor DeepseekV41FusedMoePost::run(const DeferredFinalizeOutput& routed,
    const at::Tensor& shared,const at::Tensor& residual,const DeepseekHcTriplet& stats) const {
  const auto rows=residual.size(0);
  if(routed.top_k!=top_k_ || routed.expert_weights.scalar_type()!=at::kFloat ||
     routed.expert_weights.sizes()!=at::IntArrayRef({rows,top_k_}) ||
     !routed.expert_weights.is_contiguous() || !shared.is_contiguous() ||
     shared.sizes()!=at::IntArrayRef({rows,hidden_}) || !residual.is_contiguous() ||
     !stats.post.is_contiguous() || !stats.combine.is_contiguous())
    throw std::invalid_argument("fused V4.1 MoE post: unexpected deferred finalize or HC inputs");
  auto out=at::empty({rows,hidden_},residual.options());
  auto mhc_out=at::empty_like(residual);
  comm_->moe_finalize_all_reduce_mhc_post(kernel_,out,routed.gemm2_out,
      routed.expanded_idx_to_permuted_idx,routed.expert_weights,shared,mhc_out,residual,
      stats.post,stats.combine);
  return mhc_out;
}
DeepseekHcState DeepseekV41FusedMoePost::run_quant(const DeferredFinalizeOutput& routed,
    const at::Tensor& shared,const at::Tensor& residual,const DeepseekHcTriplet& stats,
    const at::Tensor& norm_weight,double eps) const {
  const auto rows=residual.size(0);
  if(routed.top_k!=top_k_ || routed.expert_weights.scalar_type()!=at::kFloat ||
     routed.expert_weights.sizes()!=at::IntArrayRef({rows,top_k_}) ||
     !routed.expert_weights.is_contiguous() || !shared.is_contiguous() ||
     shared.sizes()!=at::IntArrayRef({rows,hidden_}) || !residual.is_contiguous() ||
     !stats.post.is_contiguous() || !stats.combine.is_contiguous() || !stats.pre.is_contiguous() ||
     !can_quant(rows))
    throw std::invalid_argument("fused V4.1 MoE post: unexpected deferred finalize or HC inputs");
  auto out=at::empty({rows,hidden_},residual.options());
  auto mhc_out=at::empty_like(residual);
  auto normalized=at::empty({rows,hidden_},residual.options());
  auto quantized=at::empty({rows,hidden_},residual.options().dtype(at::kFloat8_e4m3fn));
  // UE8M0 scales, 128x4 swizzled: one 128-row tile.
  auto scales=at::empty({hidden_/32*128},residual.options().dtype(at::kByte));
  comm_->moe_finalize_all_reduce_mhc_post_combine_norm_quant(quant_kernel_,out,routed.gemm2_out,
      routed.expanded_idx_to_permuted_idx,routed.expert_weights,shared,mhc_out,residual,
      stats.post,stats.combine,stats.pre,norm_weight,eps,normalized,quantized,scales);
  return {mhc_out,stats.pre,normalized,quantized,scales};
}
std::shared_ptr<const DeepseekV41FusedAttnPost> DeepseekV41FusedAttnPost::make(
    const PackageKernels& kernels, CustomAllReduceV2* comm, std::int64_t world_size,
    std::int64_t hidden, std::int64_t hc_mult) {
  // The top-k 1 instance of the MoE post module, with identity routing.
  if(!comm || hc_mult!=4 || hidden!=5120 || !comm->supports_moe_finalize_mhc_post())return nullptr;
  const auto id="moe_finalize_all_reduce_mhc_post_"+std::to_string(world_size)+"_"+
      std::to_string(hidden)+"_1_"+std::to_string(hidden/1024)+"_true_fp32_t_true";
  const auto module=kernels.find_jit_module(id);
  if(module.empty())return nullptr;
  const auto options=at::TensorOptions().device(at::kCUDA,kernels.device_index());
  return std::make_shared<DeepseekV41FusedAttnPost>(*comm,
      reinterpret_cast<void*>(kernels.tvm_function(module,"run_norm")),hidden,
      at::arange(384,options.dtype(at::kInt)),at::ones({384,1},options.dtype(at::kFloat)));
}
DeepseekV41FusedAttnPost::DeepseekV41FusedAttnPost(CustomAllReduceV2& comm,void* kernel,
    std::int64_t hidden,at::Tensor idx,at::Tensor weights)
    :comm_(&comm),kernel_(kernel),hidden_(hidden),idx_(std::move(idx)),weights_(std::move(weights)) {}
bool DeepseekV41FusedAttnPost::can_fuse(std::int64_t rows) const {
  return rows>0 && rows<=384 && rows*hidden_*2<=comm_->max_push_size();
}
std::pair<at::Tensor,at::Tensor> DeepseekV41FusedAttnPost::run(const at::Tensor& partial,
    const at::Tensor& residual,const DeepseekHcTriplet& stats,const at::Tensor& norm_weight,
    double eps) const {
  const auto rows=residual.size(0);
  if(partial.sizes()!=at::IntArrayRef({rows,hidden_}) || !partial.is_contiguous() ||
     partial.scalar_type()!=at::kBFloat16 || !residual.is_contiguous() ||
     !stats.pre.is_contiguous() || !stats.post.is_contiguous() || !stats.combine.is_contiguous())
    throw std::invalid_argument("fused V4.1 attention post: unexpected partial or HC inputs");
  auto out=at::empty({rows,hidden_},partial.options());
  auto mhc_out=at::empty_like(residual);
  auto normalized=at::empty({rows,hidden_},partial.options());
  comm_->all_reduce_mhc_post_combine_norm(kernel_,out,partial,idx_.narrow(0,0,rows),
      weights_.narrow(0,0,rows),mhc_out,residual,stats.post,stats.combine,stats.pre,
      norm_weight,eps,normalized);
  return {mhc_out,normalized};
}
DeepseekV41DecoderLayer::DeepseekV41DecoderLayer(
    DeepseekV41Parameters& parameters, const json::Value& input,
    const PackageKernels& kernels, DeepseekAotOps& ops, std::int64_t num_sms,
    std::int64_t layer, LinearParallelGroup tp, bool compensated) : kernels_(&kernels) {
  const auto config=deepseek_v41_config_defaults(normalize_deepseek_v41_config(input));
  const auto n=[&](const char* key){return config.at(key).integer();};
  if (layer<0 || layer>=n("num_hidden_layers") ||
      !config.at("hc_pre_from_prev_sublayer").boolean() || config.at("q_head_norm").boolean())
    throw std::invalid_argument("invalid V4.1 target decoder configuration");
  dump_prefix_="model.layers."+std::to_string(layer);
  dump_rank_=tp.rank_in_group==0;
  device_index_=kernels.device_index();
  hidden_=n("hidden_size"); hc_mult_=n("hc_mult"); eps_=config.at("rms_norm_eps").number();
  auto& c=moe_config_;
  c.hidden_size=hidden_; c.moe_intermediate_size=n("moe_intermediate_size");
  c.n_shared_experts=n("n_shared_experts"); c.n_routed_experts=n("n_routed_experts");
  c.num_experts_per_tok=n("num_experts_per_tok"); c.num_hash_layers=config.object().contains("num_hash_layers") ? n("num_hash_layers") : 0;
  // DeepseekV2MoE explicitly overrides grouped routing for the V4 family.
  c.n_group=1; c.topk_group=1;
  c.scoring_func=config.at("scoring_func").string();
  c.norm_topk_prob=config.at("norm_topk_prob").boolean();
  c.routed_scaling_factor=config.at("routed_scaling_factor").number();
  c.swiglu_limit=config.at("swiglu_limit").number();
  c.moe_runner_backend=parameters.moe_runner_backend();
  const auto base="model.layers."+std::to_string(layer), mlp=base+".mlp";
  const auto t=[&](const std::string& name)->const at::Tensor& {return parameters.tensor(name);};
  if(parameters.vision()) {
    image_token_id_=n("image_token_id");
    vision_correction_bias_=t(mlp+".gate.e_score_correction_bias_vl");
  }
  const auto experts=mlp+".experts.";
  const bool nvfp4 = parameters.nvfp4_experts(layer);
  const bool adaptive = c.moe_runner_backend == "humming_adaptive";
  auto make_experts = [&](std::variant<Mxfp4MoeWeights, Nvfp4MoeWeights> weights, std::int64_t ep) {
    return std::make_unique<DeepseekV2MoE>(c,ops,num_sms,
        parameters.linear(mlp+".shared_experts.gate_up_proj"),
        parameters.linear(mlp+".shared_experts.down_proj"),
        t(mlp+".gate.weight"),t(mlp+".gate.e_score_correction_bias"),
        std::move(weights),tp.world_size,true,&kernels,ep,
        tp.rank_in_group/(tp.world_size/ep));
  };
  const std::string scale = nvfp4 ? "_weight_scale" : "_weight_scale_inv";
  auto take = [&](const std::string& field) { return parameters.take(experts + field); };
  std::variant<Mxfp4MoeWeights, Nvfp4MoeWeights> loaded;
  if (nvfp4) {
    loaded = Nvfp4MoeWeights{take("w13_weight"), take("w2_weight"), take("w13" + scale),
        take("w2" + scale), take("w13_weight_scale_2"), take("w2_weight_scale_2"),
        take("w13_input_scale"), take("w2_input_scale")};
  } else {
    loaded = Mxfp4MoeWeights{take("w13_weight"), take("w2_weight"),
                             take("w13" + scale), take("w2" + scale)};
  }
  const auto group_width = c.moe_intermediate_size / tp.world_size;
  const auto extra_groups = ((group_width % humming_fp8_group_width) * tp.world_size +
                             humming_fp8_group_width - 1) / humming_fp8_group_width;
  const auto rotation = (layer * extra_groups) % tp.world_size;
  decltype(loaded) small;
  if (adaptive) {
    auto* group=parameters.expert_group();
    if (!group || group->world_size()!=tp.world_size)
      throw std::invalid_argument("adaptive Humming requires the complete MoE group during loading");
    small = std::visit([&](const auto& weights) -> decltype(loaded) {
      return reshard_fp4_experts(weights, *group, rotation, symmetric_peer_copies_available(*group));
    }, loaded);
  }
  moe_=make_experts(std::move(loaded),parameters.moe_ep_size());
  if (adaptive) {
    tp_moe_=make_experts(std::move(small),1);
    auto packed=[](const DeepseekV2MoE& runner) -> ExpertLayoutStorage::Weights {
      return {runner.routed_w13(),runner.routed_w2(),runner.routed_w13_scale(),runner.routed_w2_scale()};
    };
    expert_storage_=std::make_shared<ExpertLayoutStorage>(packed(*moe_),packed(*tp_moe_),
        *parameters.expert_group(),c.moe_intermediate_size,rotation,parameters.expert_barrier(),
        nvfp4 ? HummingPackedReshard::Layout::W4A16 : HummingPackedReshard::Layout::W4A8,
        parameters.expert_layout_prefill_policy());
    // Below one routed slot per SM per expert owner, distribute each expert
    // over TP. All ranks see the same gathered graph-bucket or eager shape.
    tp_max_tokens_ = num_sms * parameters.moe_ep_size() / c.num_experts_per_tok;
  }
  if (memory_trace_enabled()) {
    const int device = moe_->routed_w13().get_device();
    memory_trace_print(device, "decoder_layer", memory_trace_sample(device),
                       "layer=" + std::to_string(layer));
  }
  parameters.replace(experts+"w13_weight",moe_->routed_w13());
  parameters.replace(experts+"w2_weight",moe_->routed_w2());
  parameters.replace(experts+"w13"+scale,moe_->routed_w13_scale());
  parameters.replace(experts+"w2"+scale,moe_->routed_w2_scale());
  DeepseekHyperconnectionParams hp{.hc_mult=hc_mult_,.hidden_size=hidden_,
      .rms_norm_eps=eps_,.hc_eps=config.at("hc_eps").number(),.post_mult_value=2.0,
      .sinkhorn_iters=n("hc_sinkhorn_iters")};
  const auto hc=[&](const std::string& part,const std::string& norm) {
    return std::make_unique<DeepseekV4Hyperconnection>(kernels,ops,
        t(base+part+"_fn"),t(base+part+"_scale"),t(base+part+"_base"),
        t(base+norm+".weight"),hp,compensated,true,true);
  };
  attention_hc_=hc(".hc_attn",".input_layernorm");
  ffn_hc_=hc(".hc_ffn",".post_attention_layernorm");
  const auto& layers=config.at("engram_layer_ids").array();
  for (std::size_t i=0;i<layers.size();++i) if (layers[i].integer()==layer) {
    const auto layout=DeepseekV41EngramLayout::build(layers.size(),n("engram_max_ngram_size"),n("engram_n_heads"),n("engram_vocab_size"));
    const auto range=layout.shard_range(i,config.at("engram_num_embeddings").array()[i].integer(),tp.rank_in_group,tp.world_size);
    engram_start_=range.first;
    engram_columns_=(n("engram_max_ngram_size")-1)*n("engram_n_heads");
    engram_projection_=&parameters.linear(base+".engram.wkv");
    engram_=&parameters.engram(base+".engram.embed");
    engram_q_=t(base+".engram.q_weight"); engram_k_=t(base+".engram.k_weight");
  }
}
DeepseekHcState DeepseekV41DecoderLayer::forward(
    DeepseekHcState state,const at::Tensor& input_ids,const at::Tensor& hash_ids,
    const Attention& attention,const AllReduce& call,
    const std::function<void(const at::Tensor&)>& capture_attention_input,ForwardMode mode,
    const AttentionStages* stages,PendingRows* incoming,PendingRows* outgoing) const {
  if (!attention || !call || state.residual.dim()!=3 ||
      state.residual.size(1)!=hc_mult_ || state.residual.size(2)!=hidden_ ||
      input_ids.dim()!=1 || input_ids.numel()!=state.residual.size(0))
    throw std::invalid_argument("invalid V4.1 decoder inputs/transport");
  const auto finish_incoming=[&]() {
    if(incoming && *incoming) { auto finish=std::move(*incoming); *incoming={}; finish(); }
  };
  if (!input_ids.numel()) {
    finish_incoming();
    if (call.dp_rows()) forward_idle(call);
    return state;
  }
  const auto main_stream=c10::cuda::getCurrentCUDAStream(device_index_);
  const bool overlap_stats=stats_stream_ && attention_hc_->stats_stream_policy().allows(mode,input_ids.numel());
  const auto fork_stats=[&]() {
    if(overlap_stats) {
      stats_input_ready_.record(main_stream);stats_input_ready_.block(*stats_stream_);
    }
  };
  const auto mix_stats=[&](const DeepseekV4Hyperconnection& hc,const at::Tensor& residual) {
    if(!overlap_stats)return hc.mix_stats(residual);
    auto stats=hc.mix_stats(residual,stats_stream_);
    stats_done_.record(*stats_stream_);
    return stats;
  };
  const auto dump=[&](const std::string& name,const at::Tensor& t) {
    if(dump_rank_ && debug_tensor_dump_enabled()) debug_tensor_dump(dump_prefix_+name,t);
  };
  const auto* rows = call.dp_rows();
  const bool two_batch = rows && rows->two_batch && !use_tp(rows->batch->global_dp_buffer_len, call);
  const bool split = two_batch && stages && stages->core && stages->project && !overlap_stats &&
      rows->config->topology.attn_tp_size() == 1 && !debug_tensor_dump_enabled();
  // The previous layer's second-child rows: the head split runs this layer's
  // first-child head first; anything else needs every row now.
  const bool head_split = split && incoming && *incoming && stages->prepare && stages->prepared &&
      !has_engram();
  if (!head_split) finish_incoming();
  dump(".residual_in",state.residual);
  dump(".pre_in",state.pre);
  if (has_engram()) {
    if (!hash_ids.defined() || hash_ids.sizes()!=at::IntArrayRef({input_ids.numel(),engram_columns_}))
      throw std::invalid_argument("V4.1 Engram layer requires its hash columns");
    auto gathered=engram_->forward(*kernels_,hash_ids,[&](at::Tensor& t){call(t);},call.dp_rows())
        .flatten(1);
    dump(".engram.hash_ids",hash_ids);
    dump(".engram.gather",gathered);
    auto kv=engram_projection_->forward(gathered);
    state.residual=deepseek_v41_engram_gate(*kernels_,state.residual,kv,engram_q_,engram_k_,eps_,1e-6,
        image_token_id_?input_ids:at::Tensor{},image_token_id_);
  }
  dump(".engram_out",state.residual);
  const auto two_batch_moe = [&](const at::Tensor& x, bool defer) {
    auto route_local = [&](const at::Tensor& x) {
      const auto route = moe_->route(x, input_ids, vision_correction_bias_,
          image_token_id_, image_token_id_ ? 1e-20 : 0.0);
      return at::cat({route.ids, route.weights.view(at::kInt)}, 1);
    };
    auto unpack = [&](const at::Tensor& packed) {
      const auto k = moe_config_.num_experts_per_tok;
      DeepseekV4RoutingOutput routing;
      routing.ids = packed.narrow(1, 0, k).contiguous();
      routing.weights = packed.narrow(1, k, k).contiguous().view(at::kFloat);
      return routing;
    };
    const bool local_shared = deepseek_v41_local_shared(moe_config_.moe_runner_backend,
        rows->config->topology.attn_tp_size());
    // Local shared experts: the gathered children carry no shared term; the
    // rank's own rows get theirs after the return.
    std::function<at::Tensor(const at::Tensor&)> shared = [&](const at::Tensor& child) {
      return local_shared ? at::zeros_like(child) : moe_->shared_expert(child);
    };
    if (local_shared) {
      auto local_out = moe_->shared_expert(x);
      at::Tensor routed_out;
      if (rows->config->fused_moe_finalize) {
        expert_storage_->select(false);
        routed_out = rows->two_batch->forward_deferred(x, route_local, shared,
            [&](const at::Tensor& hidden, const at::Tensor& packed) {
          auto parts = moe_->routed_experts_deferred(hidden, unpack(packed));
          return [this, parts](std::int64_t start, at::Tensor slot, const at::Tensor& shard) {
            return moe_->finish_expert_rows(parts, start, shard, slot);
          };
        }, defer);
      } else {
        routed_out = rows->two_batch->forward(x, route_local, shared,
            [&](const at::Tensor& hidden, const at::Tensor& packed) {
          return routed_forward(hidden, unpack(packed), false);
        }, defer);
      }
      if (defer) rows->two_batch->join_second_early();
      return routed_out.add_(local_out);
    }
    if (rows->config->fused_moe_finalize) {
      expert_storage_->select(false);
      return rows->two_batch->forward_deferred(x, route_local, shared,
          [&](const at::Tensor& hidden, const at::Tensor& packed) {
        auto parts = moe_->routed_experts_deferred(hidden, unpack(packed));
        // Like the unfused path, each child's sum overwrites its gathered
        // input rows, which the experts and shared projection have consumed.
        return [this, parts](std::int64_t start, at::Tensor slot, const at::Tensor& shard) {
          return moe_->finish_expert_rows(parts, start, shard, slot);
        };
      }, defer);
    } else {
      return rows->two_batch->forward(x, route_local, shared,
          [&](const at::Tensor& hidden, const at::Tensor& packed) {
        return routed_forward(hidden, unpack(packed), false);
      }, defer);
    }
  };
  if (split) {
    // Per-child attention tail: each child's output projection, mHC post,
    // FFN mix and combine run on its rows with the parent's kernels, and the
    // first child's MoE gather overlaps the second child's tail. Attention
    // TP is 1, so there is no attention sum to split.
    const auto parent = state.residual.size(0), first = rows->two_batch->first_rows();
    const auto start_of = [&](std::size_t child) { return child == 0 ? std::int64_t{0} : first; };
    const auto count_of = [&](std::size_t child) { return child == 0 ? first : parent - first; };
    DeepseekHcTriplet stats;
    at::Tensor core;
    if (head_split) {
      // Head per child: mix, combine and the row-wise attention head of the
      // first child run while the previous layer returns the second child.
      auto input = at::empty({parent, hidden_}, state.residual.options());
      std::array<DeepseekHcTriplet, 2> attn;
      std::array<at::Tensor, 2> q_lora;
      for (std::size_t child = 0; child < 2; ++child) {
        if (child == 1) finish_incoming();
        const auto start = start_of(child), count = count_of(child);
        const auto part = [&](const at::Tensor& t) { return t.narrow(0, start, count); };
        attn[child] = attention_hc_->mix_stats(part(state.residual), {}, parent);
        (void)attention_hc_->combine({part(state.residual), part(state.pre)}, parent, part(input));
        q_lora[child] = stages->prepare(part(input), start, count);
      }
      if(capture_attention_input)capture_attention_input(state.residual);
      stats = {at::cat({attn[0].pre, attn[1].pre}), at::cat({attn[0].post, attn[1].post}),
               at::cat({attn[0].combine, attn[1].combine})};
      core = stages->prepared(input, at::cat({q_lora[0], q_lora[1]}));
    } else {
      if(capture_attention_input)capture_attention_input(state.residual);
      stats = attention_hc_->mix_stats(state.residual);
      core = stages->core(attention_hc_->combine(state));
    }
    auto residual = at::empty_like(state.residual);
    auto moe_input = at::empty({parent, hidden_}, state.residual.options());
    std::array<DeepseekHcTriplet, 2> ffn;
    for (std::size_t child = 0; child < 2; ++child) {
      const auto start = start_of(child), count = count_of(child);
      const auto part = [&](const at::Tensor& t) { return t.narrow(0, start, count); };
      auto output = stages->project(core, start, count);
      call.finish_attention(output);
      (void)attention_hc_->post(output, part(state.residual),
          {part(stats.pre), part(stats.post), part(stats.combine)}, parent, part(residual));
      ffn[child] = ffn_hc_->mix_stats(part(residual), {}, parent);
      (void)ffn_hc_->combine({part(residual), part(stats.pre)}, parent, part(moe_input));
      rows->two_batch->issue_gather(child, moe_input);
    }
    core = at::Tensor{};
    state = {std::move(residual), stats.pre};
    const DeepseekHcTriplet ffn_stats{at::cat({ffn[0].pre, ffn[1].pre}),
        at::cat({ffn[0].post, ffn[1].post}), at::cat({ffn[0].combine, ffn[1].combine})};
    const bool defer = outgoing != nullptr;
    auto moe_output = two_batch_moe(moe_input, defer);
    if (!defer) return ffn_hc_->post(moe_output, state.residual, ffn_stats);
    // The first child's rows now; the next layer finishes the second child's.
    auto result = at::empty_like(state.residual);
    const auto post_child = [this, parent, moe_output, input = state.residual, ffn_stats, result](
        std::int64_t start, std::int64_t count) {
      const auto part = [&](const at::Tensor& t) { return t.narrow(0, start, count); };
      (void)ffn_hc_->post(part(moe_output), part(input),
          {part(ffn_stats.pre), part(ffn_stats.post), part(ffn_stats.combine)}, parent, part(result));
    };
    post_child(start_of(0), count_of(0));
    *outgoing = [post_child, two_batch = rows->two_batch, start = start_of(1), count = count_of(1)]() {
      two_batch->join_second();
      post_child(start, count);
    };
    return {result, ffn_stats.pre};
  }
  if(capture_attention_input)capture_attention_input(state.residual);
  fork_stats();
  DeepseekHcTriplet stats;
  const bool precomputed=state.next_pre.defined() && state.next_pre.size(0)==state.residual.size(0) &&
      !overlap_stats && !has_engram();
  if(precomputed)stats={state.next_pre,state.next_post,state.next_combine};
  else if(!overlap_stats)stats=mix_stats(*attention_hc_,state.residual);
  // The previous MoE post may have produced this input and its MXFP8 form.
  const bool from_previous=state.normed.defined() && !has_engram() &&
      state.normed.size(0)==state.residual.size(0);
  auto attn_input=from_previous ? state.normed : attention_hc_->combine(state);
  struct ClearStaged { ~ClearStaged() { mxfp8_staged()={}; } } clear_staged;
  if(from_previous && state.normed_mxfp8.defined())
    mxfp8_staged()={attn_input.data_ptr(),attn_input.size(0),attn_input.size(1),
        Mxfp8Activation{state.normed_mxfp8,state.normed_scales}};
  dump(".attn.input",attn_input);
  auto output=attention(attn_input);
  mxfp8_staged()={};
  attn_input=at::Tensor{};
  // The fused attention post also produces the MoE input.
  const bool fuse_attn=fused_attn_post_ && !call.dp_rows() && output.dim()==2 &&
      output.is_contiguous() && output.scalar_type()==at::kBFloat16 &&
      fused_attn_post_->can_fuse(output.size(0));
  if(!fuse_attn)call.finish_attention(output);
  dump(".attn.output",output);
  if(overlap_stats) {
    stats=mix_stats(*attention_hc_,state.residual);
    stats_done_.block(main_stream);
  }
  dump(".attn.pre",stats.pre);
  dump(".attn.post",stats.post);
  dump(".attn.combine",stats.combine);
  at::Tensor ffn_input;
  std::optional<DeepseekHcTriplet> mega_ffn_stats;
  if(fuse_attn) {
    auto fused=fused_attn_post_->run(output,state.residual,stats,ffn_hc_->norm_weight(),eps_);
    state={std::move(fused.first),stats.pre};
    ffn_input=std::move(fused.second);
  } else if(mhc_post_combine_prefill(output,stats,two_batch)) {
    // The attention mHC post and the FFN combine
    // plus norm in one pass over the residual (prefill rows on a DP rank).
    auto residual_out=at::empty_like(state.residual);
    ffn_input=at::empty({output.size(0),hidden_},output.options());
    auto& gemm=kernels_->deep_gemm();
    if(!overlap_stats && !debug_tensor_dump_enabled() && gemm.mega_mhc_supported(hidden_,hc_mult_)) {
      // DeepGEMM Mega mHC: the same post and combine plus norm, and the FFN's
      // mixes (TF32 projection, Sinkhorn) from the new residual, in one kernel.
      const auto m=output.size(0);
      const auto f32=output.options().dtype(at::kFloat);
      DeepseekHcTriplet ffn{at::empty({m,hc_mult_},f32),at::empty({m,hc_mult_},f32),
                            at::empty({m,hc_mult_,hc_mult_},f32)};
      const auto& p=ffn_hc_->params();
      gemm.mega_mhc_shifted(output,state.residual,stats.pre,stats.post,stats.combine,
          ffn_hc_->fn(),ffn_hc_->scale(),ffn_hc_->base(),ffn_hc_->norm_weight(),
          {.hc_norm=static_cast<float>(p.rms_norm_eps),.hc_pre=static_cast<float>(p.hc_eps),
           .post_scale=static_cast<float>(p.post_mult_value),.sinkhorn=static_cast<float>(p.hc_eps),
           .norm=static_cast<float>(eps_),.sinkhorn_iters=static_cast<int>(p.sinkhorn_iters)},
          residual_out,ffn.pre,ffn.post,ffn.combine,ffn_input);
      mega_ffn_stats=std::move(ffn);
    } else
    tvm_ffi_call(kernels_->tvm_function("mhc_post_combine_norm_prefill","run"),output.device(),
        output,state.residual,stats.post,stats.combine,stats.pre,ffn_hc_->norm_weight(),
        residual_out,ffn_input,static_cast<float>(eps_));
    state={std::move(residual_out),stats.pre};
  } else state=attention_hc_->post(output,state.residual,stats);
  dump(".attn.residual",state.residual);
  if(mega_ffn_stats) stats=std::move(*mega_ffn_stats);
  else {
    fork_stats();
    if(!overlap_stats)stats=mix_stats(*ffn_hc_,state.residual);
  }
  // Select the expert layout using the parent batch. The children must use
  // the same weights and arithmetic as the unsplit MoE.
  if (two_batch) {
    output = two_batch_moe(ffn_hc_->combine(state), false);
  } else {
    const auto moe_local=ffn_input.defined()?ffn_input:ffn_hc_->combine(state);
    const bool local_shared=call.dp_rows() && deepseek_v41_local_shared(moe_config_.moe_runner_backend,
        call.dp_rows()->config->topology.attn_tp_size());
    std::optional<DeepseekV4RoutingOutput> gathered_routing;
    auto prequant = local_shared ? prequant_moe(call, moe_local, input_ids) : std::nullopt;
    if (prequant) gathered_routing = std::move(prequant->routing);
    const auto moe=prequant ? std::move(prequant->transport) : call.bind_moe(moe_local,input_ids);
    const auto& x=moe.input;
    const auto& shared_input=local_shared ? moe_local : x;
    // A prequantized gather leaves the BF16 input a placeholder.
    if(!prequant) dump(".ffn.input",x);
    // Dual-stream MoE: fork before routing, issue the routed branch first, then
    // reuse the family's one shared-expert stream.
    const bool overlap_shared=x.size(0)>0 && get_is_capture_mode();
    std::optional<c10::cuda::CUDAStream> shared_stream;
    if(overlap_shared) {
      shared_stream=deepseek_v4_alt_stream(device_index_,0);
      moe_input_ready_.record(main_stream);moe_input_ready_.block(*shared_stream);
      c10::cuda::CUDACachingAllocator::recordStream(shared_input.storage().data_ptr(),*shared_stream);
    }
    // Vision routing renormalizes with a 1e-20 sum epsilon.
    auto routing=gathered_routing ? std::move(*gathered_routing)
        : moe_->route(x,moe.input_ids,vision_correction_bias_,image_token_id_,image_token_id_?1e-20:0.0);
    dump(".mlp.gate",routing.logits);
    dump(".mlp.topk_weights",routing.weights);
    dump(".mlp.topk_ids",routing.ids);
    moe_->exclude_rows(routing,moe.padding_rows);
    const bool tp = use_tp(x.size(0), call);
    // run_moe_post fuses deferred finalize into the push-plane collective.
    // Attention DP gathers MoE rows that differ from this shard's residual
    // rows, so only TP-only plans can fuse the post.
    const bool fuse_post=fused_moe_post_ && !call.dp_rows() &&
        moe_config_.moe_runner_backend != "humming_adaptive" && moe_->supports_deferred_finalize() &&
        routing.weights.scalar_type()==at::kFloat && fused_moe_post_->can_fuse(x.size(0));
    // The expert-parallel return takes the routed rows unfinalized: one
    // launch stores them plus the shared shard where the return reads them.
    const bool defer_return=!fuse_post && !tp && x.size(0)>0 &&
        moe_config_.moe_runner_backend == "humming_adaptive" && moe_->supports_deferred_finalize() &&
        routing.weights.scalar_type()==at::kFloat && x.scalar_type()==at::kBFloat16 &&
        !debug_tensor_dump_enabled();
    std::optional<DeferredFinalizeOutput> deferred, returned;
    at::Tensor routed;
    if (prequant) {
      if (tp || fuse_post) throw std::logic_error("V4.1 prequantized MoE gather requires expert-parallel experts");
      stage_prequant(*prequant, x);
    }
    if(fuse_post)deferred=moe_->routed_experts_deferred(x,routing);
    else if(defer_return) {
      if(expert_storage_)expert_storage_->select(false);
      returned=moe_->routed_experts_deferred(x,routing);
    } else routed=routed_forward(x,routing,tp);
    if (prequant) check_prequant_taken(*prequant);
    at::Tensor shared;
    if(shared_stream) {
      {
        c10::cuda::CUDAStreamGuard guard(*shared_stream);
        shared=moe_->shared_expert(shared_input);
        shared_done_.record(*shared_stream);
        c10::cuda::CUDACachingAllocator::recordStream(shared.storage().data_ptr(),main_stream);
      }
      shared_done_.block(main_stream);
    } else shared=moe_->shared_expert(shared_input);
    dump(".mlp.shared_experts",shared);
    if(deferred) {
      if(overlap_stats) {
        stats=mix_stats(*ffn_hc_,state.residual);
        stats_done_.block(main_stream);
      }
      dump(".ffn.pre",stats.pre);
      dump(".ffn.post",stats.post);
      dump(".ffn.combine",stats.combine);
      if(next_attn_norm_.defined() && fused_moe_post_->can_quant(x.size(0)) && !debug_tensor_dump_enabled())
        state=fused_moe_post_->run_quant(*deferred,shared,state.residual,stats,next_attn_norm_,eps_);
      else state={fused_moe_post_->run(*deferred,shared,state.residual,stats),stats.pre};
      dump(".ffn.residual",state.residual);
      return state;
    }
    dump(".mlp.experts",routed);
    if(returned)
      output=moe.return_sharded_deferred([&](const at::Tensor& shard,const at::Tensor& destination) {
        return moe_->finish_expert_rows(*returned,0,shard,destination);
      },shared,tp);
    else if (local_shared) {
      output = moe.return_output(std::move(routed), tp);
      output.add_(shared);
    } else
    output = moe_config_.moe_runner_backend == "humming_adaptive"
        ? moe.return_sharded_output(std::move(routed), shared, tp)
        : moe.return_output(routed + shared, tp);
  }
  dump(".ffn.output",output);
  if(overlap_stats) {
    stats=mix_stats(*ffn_hc_,state.residual);
    stats_done_.block(main_stream);
  }
  dump(".ffn.pre",stats.pre);
  dump(".ffn.post",stats.post);
  dump(".ffn.combine",stats.combine);
  if(next_attention_hc_ && !overlap_stats && !two_batch && mhc_post_combine_prefill(output,stats,two_batch) &&
     !debug_tensor_dump_enabled() && kernels_->deep_gemm().mega_mhc_supported(hidden_,hc_mult_)) {
    // DeepGEMM Mega mHC: this FFN's post, the next attention's mixes from the
    // new residual and its combined, normalized input, in one kernel.
    const auto m=output.size(0);
    const auto f32=output.options().dtype(at::kFloat);
    const auto& next=*next_attention_hc_;
    const auto& p=next.params();
    DeepseekHcState out{at::empty_like(state.residual),stats.pre};
    out.normed=at::empty({m,hidden_},output.options());
    out.next_pre=at::empty({m,hc_mult_},f32); out.next_post=at::empty({m,hc_mult_},f32);
    out.next_combine=at::empty({m,hc_mult_,hc_mult_},f32);
    kernels_->deep_gemm().mega_mhc_shifted(output,state.residual,stats.pre,stats.post,stats.combine,
        next.fn(),next.scale(),next.base(),next.norm_weight(),
        {.hc_norm=static_cast<float>(p.rms_norm_eps),.hc_pre=static_cast<float>(p.hc_eps),
         .post_scale=static_cast<float>(p.post_mult_value),.sinkhorn=static_cast<float>(p.hc_eps),
         .norm=static_cast<float>(eps_),.sinkhorn_iters=static_cast<int>(p.sinkhorn_iters)},
        out.residual,out.next_pre,out.next_post,out.next_combine,out.normed);
    return out;
  }
  state=ffn_hc_->post(output,state.residual,stats);
  dump(".ffn.residual",state.residual);
  return state;
}
bool DeepseekV41DecoderLayer::use_tp(std::int64_t tokens, const AllReduce& call) const {
  if (!expert_storage_) return false;
  const auto* rows = call.dp_rows();
  if (rows && rows->batch->is_extend_in_batch && !get_is_capture_mode()) {
    const auto& counts = rows->batch->original_global_num_tokens_cpu;
    if (counts)
      return expert_storage_->prefill_layout(
          use_tensor_parallel_experts(tokens, tp_max_tokens_, *counts));
  }
  expert_storage_->end_prefill_streak();
  return use_tensor_parallel_experts(tokens, tp_max_tokens_);
}

at::Tensor DeepseekV41DecoderLayer::routed_forward(const at::Tensor& input,
    const DeepseekV4RoutingOutput& routing, bool tp) const {
  if (expert_storage_) expert_storage_->select(tp);
  const auto& layer = tp ? *tp_moe_ : *moe_;
  return layer.routed_experts(input, routing);
}

std::optional<DeepseekV41DecoderLayer::PrequantMoe> DeepseekV41DecoderLayer::prequant_moe(
    const AllReduce& call, const at::Tensor& local, const at::Tensor& input_ids) const {
  const auto* rows = call.dp_rows();
  // MXFP8 for the MXFP4 TRT-LLM runner; otherwise the routed method's own
  // row-wise quantization (NVFP4 TRT-LLM). Both are fixed per model, so
  // every rank takes the same branch.
  const bool mxfp8 = moe_config_.moe_runner_backend == "flashinfer_mxfp4";
  if (!rows ||
      !(mxfp8 ? hidden_ % 32 == 0 : moe_->supports_prequantized_rows()) ||
      use_tp(rows->batch->global_dp_buffer_len, call) || !call.moe_parts_eligible())
    return std::nullopt;
  // NVFP4 rows need the scale every rank agreed at startup.
  if (!mxfp8 && !prequant_scale_agreed_) return std::nullopt;
  const auto k = moe_config_.num_experts_per_tok;
  const auto byte = local.options().dtype(at::kByte);
  std::vector<at::Tensor> parts;
  at::Tensor packed;
  if (local.size(0) > 0) {
    // Same routing as the gathered path, image tokens included (vision
    // correction bias, 1e-20 renormalization epsilon).
    const auto routing = moe_->route(local, input_ids, vision_correction_bias_, image_token_id_,
                                     image_token_id_ ? 1e-20 : 0.0);
    packed = at::cat({routing.ids.to(at::kInt), routing.weights.to(at::kFloat).view(at::kInt)}, 1);
  } else {
    packed = at::empty({0, 2 * k}, local.options().dtype(at::kInt));
  }
  if (mxfp8) {
    if (local.size(0) > 0) {
      static thread_local std::unique_ptr<FlashinferMxfp8Quantizer> quantizer;
      if (!quantizer || quantizer->k() != hidden_)
        quantizer = std::make_unique<FlashinferMxfp8Quantizer>(*kernels_, local.device(), hidden_,
                                                               Mxfp8ScaleLayout::Linear);
      auto q = (*quantizer)(local.contiguous());
      // NCCL carries the FP8 values as bytes.
      parts = {q.values.view(at::kByte), std::move(q.scales)};
    } else {
      parts = {at::empty({0, hidden_}, byte), at::empty({0, hidden_ / 32}, byte)};
    }
  } else {
    parts = moe_->prequantize_rows(local);
    if (parts.empty()) throw std::logic_error("V4.1 prequantized MoE rows: the method returned none");
  }
  parts.push_back(std::move(packed));
  PrequantMoe out;
  out.mxfp8 = mxfp8;
  auto transport = call.bind_moe_parts(local, parts, out.parts);
  if (!transport) return std::nullopt;
  out.transport = std::move(*transport);
  auto routes = std::move(out.parts.back());
  out.parts.pop_back();
  if (mxfp8) out.parts[0] = out.parts[0].view(at::kFloat8_e4m3fn);
  out.routing.ids = routes.narrow(1, 0, k).contiguous();
  out.routing.weights = routes.narrow(1, k, k).contiguous().view(at::kFloat);
  return out;
}

void DeepseekV41DecoderLayer::agree_prequant_input_scale(NcclGroup& group,
    std::int64_t attn_tp_size) const {
  // Each rank's scale is the max over its own experts; a gather mixes rows,
  // so every rank quantizes with one agreed scale (collective: every rank
  // calls this for every layer in order, before serving). The median of the
  // rank maxima, not the global max: some checkpoints carry outlier experts
  // whose input scale is ~30x the rest, and quantizing every row with it
  // underflows the FP8 block scales (DeepSeek-V4.1-Flash NVFP4, layers 18-27).
  if (!deepseek_v41_local_shared(moe_config_.moe_runner_backend, attn_tp_size) ||
      moe_config_.moe_runner_backend == "flashinfer_mxfp4" || !moe_->supports_prequantized_rows())
    return;
  const auto mine = moe_->prequant_input_scale();
  if (!mine.defined() || mine.numel() != 1)
    throw std::logic_error("V4.1 prequantized MoE rows need one input scale");
  const auto world = group.world_size();
  const std::vector<std::int64_t> ones(world, 1);
  auto all = at::empty({world, 1}, mine.options());
  group.all_gatherv(all, mine.reshape({1, 1}).contiguous(), ones);
  moe_->set_prequant_input_scale(std::get<0>(all.flatten().median(0)));
  prequant_scale_agreed_ = true;
}

void DeepseekV41DecoderLayer::stage_prequant(const PrequantMoe& prequant, const at::Tensor& input) const {
  if (prequant.mxfp8) {
    mxfp8_moe_staged() = {input.data_ptr(), input.size(0), input.size(1),
                          {prequant.parts[0], prequant.parts[1]}};
  } else {
    prequantized_moe_rows() = {input.data_ptr(), input.size(0), prequant.parts};
  }
}

void DeepseekV41DecoderLayer::check_prequant_taken(const PrequantMoe& prequant) const {
  if (prequant.mxfp8 ? mxfp8_moe_staged().input != nullptr : prequantized_moe_rows().input != nullptr) {
    mxfp8_moe_staged() = {};
    prequantized_moe_rows() = {};
    throw std::logic_error("V4.1 prequantized MoE gather: the experts did not take the gathered input");
  }
}

bool DeepseekV41DecoderLayer::mhc_post_combine_prefill(const at::Tensor& output,
    const DeepseekHcTriplet& stats,bool two_batch) const {
  if(two_batch || get_is_capture_mode() || !kernels_->has_module("mhc_post_combine_norm_prefill"))
    return false;
  const auto m=output.size(0);
  const auto contiguous=[](const at::Tensor& t){return t.defined() && t.is_contiguous() && t.scalar_type()==at::kFloat;};
  return m>=4096 && m<=65536 && output.dim()==2 && output.size(1)==5120 && hidden_==5120 &&
      output.is_contiguous() && output.scalar_type()==at::kBFloat16 &&
      contiguous(stats.pre) && contiguous(stats.post) && contiguous(stats.combine) &&
      stats.pre.sizes()==at::IntArrayRef({m,4}) && stats.post.sizes()==at::IntArrayRef({m,4}) &&
      stats.combine.sizes()==at::IntArrayRef({m,4,4});
}

void DeepseekV41DecoderLayer::forward_idle(const AllReduce& call) const {
  if(!call.dp_rows())throw std::logic_error("V4.1 idle forward requires an attention-DP layer call");
  const auto options=at::TensorOptions().device(at::kCUDA,device_index_);
  const auto ids=at::empty({0},options.dtype(at::kLong));
  if(has_engram())
    (void)engram_->forward(*kernels_,at::empty({0,engram_columns_},options.dtype(at::kLong)),
        [&](at::Tensor& t){call(t);},call.dp_rows());
  const auto empty=at::empty({0,hidden_},options.dtype(at::kBFloat16));
  if (deepseek_v41_local_shared(moe_config_.moe_runner_backend,
        call.dp_rows()->config->topology.attn_tp_size())) {
    if (auto prequant = prequant_moe(call, empty, ids)) {
      const auto& moe = prequant->transport;
      const bool tp = use_tp(moe.input.size(0), call);
      stage_prequant(*prequant, moe.input);
      auto routed = routed_forward(moe.input, prequant->routing, tp);
      check_prequant_taken(*prequant);
      (void)moe.return_output(std::move(routed), tp);
      return;
    }
  }
  const auto moe=call.bind_moe(empty,ids);
  if(!moe.input.size(0)) {
    (void)moe.return_output(at::zeros({0,hidden_},moe.input.options()));
    return;
  }
  auto routing=moe_->route(moe.input,moe.input_ids,vision_correction_bias_,image_token_id_,image_token_id_?1e-20:0.0);
  moe_->exclude_rows(routing,moe.padding_rows);
  const bool tp = use_tp(moe.input.size(0), call);
  auto routed = routed_forward(moe.input,routing,tp);
  if (deepseek_v41_local_shared(moe_config_.moe_runner_backend,
        call.dp_rows()->config->topology.attn_tp_size())) {
    // No local rows: the routed sum returns alone.
    (void)moe.return_output(std::move(routed), tp);
    return;
  }
  auto shared = moe_->shared_expert(moe.input);
  if (moe_config_.moe_runner_backend == "humming_adaptive")
    (void)moe.return_sharded_output(std::move(routed), shared, tp);
  else
    (void)moe.return_output(routed + shared, tp);
}
}  // namespace qvac_grid
