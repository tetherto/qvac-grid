#include "qvac_grid/models/glm5_next/glm5_next_decoder_layer.h"
#include "qvac_grid/layers/hyperconnection/package_mhc_kernels.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <algorithm>
#include <array>
#include <functional>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <numeric>

namespace qvac_grid {
Glm5NextDecoderLayer::Glm5NextDecoderLayer(ModelWeights& weights,
    const Glm5NextConfig& config, const QuantizationConfig* quant,
    std::int64_t fused_shared_experts, const std::string& prefix, int64_t layer,
    PackageKernels& kernels, const at::Device& device, int64_t rank, int64_t tp,
    Branch attention,
    std::string moe_backend, std::optional<c10::cuda::CUDAStream> alt_stream, int64_t ep_size,
    bool local_shared_experts)
    : alt_stream_(alt_stream), hidden_(config.integer("hidden_size")), hc_(config.integer("hc_mult")),
      terminal_(layer == config.integer("num_hidden_layers")-1),
      attention_(std::move(attention)), kernels_(&kernels),
      eps_(config.text_config().at("rms_norm_eps").number()),
      tuning_(json::parse("{}")) {
  config.validate_tensor_parallel_size(tp);
  const auto& c = config.text_config().object();
  if (!c.at("mhc").boolean() || layer < 0 || layer >= config.integer("num_hidden_layers") ||
      !attention_)
    throw std::invalid_argument("GLM decoder requires mHC and attention compute");
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device.index()));
  const auto bf = at::TensorOptions().device(device).dtype(at::kBFloat16);
  const auto fp = bf.dtype(at::kFloat);
  const auto width = (2+hc_)*hc_;
  const MhcParams params{hc_,hidden_,c.at("rms_norm_eps").number(),c.at("hc_eps").number(),
      2.0,config.integer("hc_sinkhorn_iters")};
  auto backend = make_package_mhc_kernels(kernels);
  // Attention (the caller) is constructed first, then MLP, norms and mHC
  // parameters. Preserve that order before the allocator is profiled.
  if (config.is_sparse_layer(layer))
    moe_ = std::make_unique<Glm5NextMoE>(weights,config,quant,fused_shared_experts,prefix+".mlp",layer,kernels,device,rank,tp,moe_backend,alt_stream,ep_size,local_shared_experts);
  else
    dense_ = std::make_unique<DenseGatedMlp>(weights,quant,prefix+".mlp",hidden_,
        config.integer("intermediate_size"),false,kernels,tuning_,device,
        local_shared_experts ? 0 : rank,local_shared_experts ? 1 : tp,
        c.at("swiglu_limit").is_null() ? std::nullopt : std::optional<double>(c.at("swiglu_limit").number()));
  attn_norm_ = at::empty({hidden_},bf); ffn_norm_ = at::empty({hidden_},bf);
  weights.add(prefix+".input_layernorm.weight",attn_norm_);
  weights.add(prefix+".post_attention_layernorm.weight",ffn_norm_);
  for (const auto& kind : {std::string("attn"),std::string("ffn")}) {
    auto base = at::empty({width},fp), scale = at::empty({3},fp);
    auto fn = at::empty({width,hc_*hidden_},fp);
    weights.add(prefix+".hc_"+kind+"_fn",fn);
    weights.add(prefix+".hc_"+kind+"_scale",scale);
    weights.add(prefix+".hc_"+kind+"_base",base);
    auto m = std::make_unique<MHC>(fn,scale,base,params,sms,backend);
    (kind == "attn" ? attn_mhc_ : ffn_mhc_) = std::move(m);
  }
}
MhcPreOutput Glm5NextDecoderLayer::read_attention(const at::Tensor& streams) const {
  return attn_mhc_->pre(streams.view({streams.size(0),hc_,hidden_}),attn_norm_);
}
MhcBoundaryOutput Glm5NextDecoderLayer::read_ffn(const at::Tensor& output,
    const at::Tensor& residual, const MhcPreOutput& coefficients) const {
  auto r = residual.view({residual.size(0),hc_,hidden_});
  // The fused FFN post/pre declines above 16 rows (DeepSeek uses 32).
  if (output.size(0) > 0 && output.size(0) <= 16)
    return ffn_mhc_->fused_post_pre(output,r,coefficients.post,coefficients.combine,ffn_norm_);
  auto next = attn_mhc_->hc_post(output,r,coefficients.post,coefficients.combine);
  return {next,ffn_mhc_->pre(next,ffn_norm_)};
}
at::Tensor Glm5NextDecoderLayer::feed_forward(const at::Tensor& input) {
  if (moe_) return moe_->forward(input);
  // A local dense layer (no gather) can see an idle shard.
  return input.size(0) ? dense_->forward(input) : at::empty_like(input);
}
at::Tensor Glm5NextDecoderLayer::finish_ffn(const at::Tensor& output,
    const MhcBoundaryOutput& state) const {
  auto streams = ffn_mhc_->hc_post(output,state.residual,state.pre.post,state.pre.combine);
  return terminal_ ? streams.mean(1) : streams.flatten(1);
}
void Glm5NextDecoderLayer::bind_stages(layer_boundary::LayerStack& stack,
    bool sparse, bool next_sparse, bool attention_over_tp, int rank, int size) {
  using namespace layer_boundary;
  if (attn_boundary_) throw std::logic_error("GLM decoder stages already bound");
  const auto pre = [this](const MHC* mhc, at::Tensor weight) -> MHCState::Pre {
    return [this, mhc, weight](at::Tensor streams, const ReadNorm& norm) {
      auto p = mhc->pre(streams.view({streams.size(0),hc_,hidden_}), norm ? weight : at::Tensor{});
      return MHCState::PreOutput{p.layer_input,p.combine,p.post,true};
    };
  };
  const auto post = [this](at::Tensor h, at::Tensor r, at::Tensor comb, at::Tensor scale) {
    return attn_mhc_->hc_post(h,r.view({r.size(0),hc_,hidden_}),scale,comb).flatten(1);
  };
  const auto fused = [this](at::Tensor h, at::Tensor r, at::Tensor comb,
      at::Tensor scale, const ReadNorm& norm) -> std::optional<MHCState::FusedOutput> {
    // The fused GLM kernel declines above 16 rows; MHCState owns the chain.
    if (h.size(0)>16) return {};
    auto value=ffn_mhc_->fused_post_pre(h,r.view({r.size(0),hc_,hidden_}),scale,comb,
        norm ? ffn_norm_ : at::Tensor{});
    return MHCState::FusedOutput{{value.pre.layer_input,value.pre.combine,value.pre.post,true},
        value.residual.flatten(1)};
  };
  residual_=std::make_shared<MHCState>(hc_,pre(attn_mhc_.get(),attn_norm_),
      pre(ffn_mhc_.get(),ffn_norm_),post,fused,terminal_,rank,size);
  auto ops=residual_->residual_ops();
  auto attn=attention_declaration(); attn.read=ops.attn_readout; attn.update=ops.attn_update;
  attn.tp_group=attention_over_tp ? SumGroup::TP : SumGroup::ATTN_TP;
  auto ffn=ffn_declaration(); ffn.sparse=sparse; ffn.read=ops.ffn_readout; ffn.update=ops.ffn_update;
  const auto norm = [this](at::Tensor weight) -> ReadNorm {
    return [this,weight](at::Tensor h,at::Tensor,const ReadOptions&) -> ReadResult {
      return {rms_norm(*kernels_,h,weight,eps_),h};
    };
  };
  auto stages=stack.append_stages({{declare_attn(attn),norm(attn_norm_),{}},
      {declare_ffn(ffn,next_sparse),norm(ffn_norm_),{}}});
  attn_boundary_=stages[0]; ffn_boundary_=stages[1];
}
void Glm5NextDecoderLayer::bind_local_moe(std::shared_ptr<NcclGroup> tp,
    std::shared_ptr<Glm5NextGatherHook> gather, std::shared_ptr<DpPackedRowGather> packed,
    std::shared_ptr<DpRowTransport> returns) {
  if (!tp || !gather) throw std::invalid_argument("GLM local shared experts need the TP group and gather hook");
  tp_group_ = std::move(tp); gather_hook_ = std::move(gather);
  packed_gather_ = std::move(packed);
  returns_ = std::move(returns);
}
struct Glm5NextDecoderLayer::LocalMoe {
  at::Tensor rows, shared;
  std::optional<at::cuda::CUDAEvent> shared_done;
  std::int64_t first = 0;
  bool shared_on_gathered = false;
  std::optional<Glm5NextMoE::Prequantized> prequantized;
  at::Tensor stage;  // The return's staging memory for the experts' output.
};
at::Tensor Glm5NextDecoderLayer::gather_local_moe(const at::Tensor& rows, ForwardBatch& batch,
    const Glm5NextGatherHook::Gather& gather, LocalMoe& local) const {
  // Every rank takes the same branches: they read the synchronized counts and
  // the capture mode, never this rank's own row count.
  const auto world = static_cast<std::int64_t>(tp_group_->world_size());
  const auto total = batch.global_dp_buffer_len;
  const bool captured = get_is_capture_mode();
  std::vector<std::int64_t> sizes;
  if (batch.dp_padding_mode == DpPaddingMode::MAX_LEN) {
    if (total % world == 0) sizes.assign(world, total / world);
  } else if (!captured && batch.global_num_tokens_cpu) {
    const auto& counts = *batch.global_num_tokens_cpu;
    if (static_cast<std::int64_t>(counts.size()) == world &&
        std::accumulate(counts.begin(), counts.end(), std::int64_t{0}) == total) sizes = counts;
  }
  if (sizes.empty() || total <= 0) {
    // A compact verify graph moves row ownership on each replay: one rank
    // contributes the shared expert of every gathered row.
    local.shared_on_gathered = true;
    return gather(rows, batch);
  }
  const auto rank = tp_group_->rank();
  const auto count = sizes[rank];
  local.first = std::accumulate(sizes.begin(), sizes.begin() + rank, std::int64_t{0});
  if (const auto live = std::min(rows.size(0), count); live > 0) {
    local.rows = rows.narrow(0, 0, live).contiguous();
    if (alt_stream_ && captured && !BreakableCudaGraph::active()) {
      // Beside the gather, router and routed experts; joined before its sum.
      at::cuda::CUDAEvent fork;
      fork.record(c10::cuda::getCurrentCUDAStream(rows.device().index()));
      fork.block(*alt_stream_);
      c10::cuda::CUDAStreamGuard guard(*alt_stream_);
      local.shared = moe_->shared(local.rows);
      local.shared_done.emplace();
      local.shared_done->record(*alt_stream_);
    } else {
      local.shared = moe_->shared(local.rows);
    }
  }
  const bool packed = packed_gather_ && batch.dp_padding_mode == DpPaddingMode::MAX_LEN && packed_gather_->fits(count);
  const bool large_extend = batch.is_extend_in_batch &&
      total * hidden_ * static_cast<std::int64_t>(rows.element_size()) > tp_group_->size_invariant_all_reduce_bytes();
  if (!moe_->prequantizes() || !(large_extend || packed)) return gather(rows, batch);
  // Gather the rows as the experts quantize them, with the experts each rank's
  // router picked for its own rows: equal slots in one exchange.
  const auto padded = std::max<std::int64_t>(count, 1);
  const auto shard = rows.size(0) >= padded ? rows.narrow(0, 0, padded).contiguous()
      : rows.size(0) ? at::constant_pad_nd(rows, {0, 0, 0, padded - rows.size(0)})
                     : at::zeros({padded, hidden_}, rows.options());
  // The FP8 scales travel as the experts take them where the slot allows it.
  const bool by_group = packed && moe_->scales_by_group() && DpPackedRowGather::groups_fit(padded, sizeof(float));
  const auto mine = moe_->prequantize(shard, by_group);
  if (packed) {
    const auto all = (*packed_gather_)({mine.values.contiguous(), mine.scales.contiguous(),
                                        mine.ids.contiguous(), mine.weights.contiguous()}, by_group ? 1 : -1);
    local.prequantized = Glm5NextMoE::Prequantized{all[0], all[1], all[2], all[3], by_group};
    if (returns_) local.stage = returns_->stage(count);
    return rows;
  }
  const auto move = [&](const at::Tensor& part) {
    const auto bytes = part.narrow(0, 0, count);
    auto all = at::empty({total, bytes.size(1)}, bytes.options());
    tp_group_->all_gatherv(all, bytes, sizes);
    return all;
  };
  const auto raw = [](const at::Tensor& part) { return part.contiguous().view(at::kByte); };
  const auto values = move(raw(mine.values));
  // One collective for the small columns, widest element first.
  const std::array<at::Tensor, 3> small{raw(mine.ids), raw(mine.scales), raw(mine.weights)};
  const auto rest = move(at::cat({small[0], small[1], small[2]}, 1));
  std::int64_t at_byte = 0;
  const auto take = [&](std::size_t i, const at::Tensor& like) {
    const auto part = rest.narrow(1, at_byte, small[i].size(1)).contiguous();
    at_byte += small[i].size(1);
    return part.view(like.scalar_type());
  };
  const auto ids = take(0, mine.ids), scales = take(1, mine.scales), weights = take(2, mine.weights);
  local.prequantized = Glm5NextMoE::Prequantized{values.view(mine.values.scalar_type()), scales, ids, weights};
  if (returns_ && batch.dp_padding_mode == DpPaddingMode::MAX_LEN &&
      std::adjacent_find(sizes.begin(), sizes.end(), std::not_equal_to<>()) == sizes.end())
    local.stage = returns_->sparse_stage(count, mine.ids, moe_->experts_per_rank());
  return rows;
}
at::Tensor Glm5NextDecoderLayer::forward_local_moe(const at::Tensor& contribution, ForwardBatch& batch) {
  LocalMoe local;
  bool gathered = false;
  struct Scope {
    Glm5NextGatherHook& hook;
    ~Scope() { hook.replace = nullptr; }
  };
  at::Tensor input;
  {
    Scope scope{*gather_hook_};
    gather_hook_->replace = [&](const at::Tensor& rows, ForwardBatch& b, const Glm5NextGatherHook::Gather& gather) {
      if (gathered || (rows.size(0) && (rows.dim() != 2 || rows.size(1) != hidden_)))
        throw std::logic_error("GLM FFN boundary: expected one gather of the normalized rows");
      gathered = true;
      return gather_local_moe(rows, b, gather, local);
    };
    input = std::get<at::Tensor>(ffn_boundary_->prepare(contribution, batch));
  }
  if (!gathered) throw std::logic_error("GLM FFN boundary did not gather its rows");
  auto output = local.prequantized ? moe_->forward_prequantized(*local.prequantized, local.stage)
      : local.shared_on_gathered && tp_group_->rank() == 0 ? moe_->forward(input) : moe_->routed(input);
  if (local.shared.defined()) {
    const auto current = c10::cuda::getCurrentCUDAStream(output.device().index());
    if (local.shared_done) {
      local.shared_done->block(current);
      c10::cuda::CUDACachingAllocator::recordStream(local.shared.storage().data_ptr(), current);
    }
    // Into this rank's slot of its partial sum; the return adds the ranks.
    output.narrow(0, local.first, local.shared.size(0)).add_(local.shared);
  }
  return std::get<at::Tensor>(ffn_boundary_->finish(output, batch));
}
at::Tensor Glm5NextDecoderLayer::forward(const at::Tensor& hidden, ForwardBatch& batch,
    layer_boundary::StageCall::Capture capture) {
  using namespace layer_boundary;
  if (!attn_boundary_) throw std::logic_error("GLM decoder used before stage construction");
  try {
    StageCall call; call.capture=std::move(capture);
    auto input=std::get<at::Tensor>(attn_boundary_->prepare(hidden,batch,std::move(call)));
    auto output=attention_(input);
    AttnTpContext::clear_attn_inputs();
    auto contribution=attn_boundary_->finish(output,batch);
    if (gather_hook_ && moe_ && moe_->local_shared())
      return forward_local_moe(std::get<at::Tensor>(contribution), batch);
    input=std::get<at::Tensor>(ffn_boundary_->prepare(contribution,batch));
    return std::get<at::Tensor>(ffn_boundary_->finish(feed_forward(input),batch));
  } catch (...) {
    residual_->clear_coefficients();
    AttnTpContext::clear_attn_inputs();
    residual_batch::clear(batch);
    throw;
  }
}
}  // namespace qvac_grid
