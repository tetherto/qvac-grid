#include "qvac_grid/layers/attention/kda_attn_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/attention/gdn_convolution.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/layers/attention/kda_cutedsl_verify.h"
#include "qvac_grid/layers/attention/kda_fused_decode.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <c10/cuda/CUDAStream.h>
#include <stdexcept>

namespace qvac_grid {
void register_kda_attention_backend(AttentionBackendRegistry& registry) {
  registry.register_backend("kda", [](const AttentionBackendContext& context) {
    const auto& p = context.get<KDAAttentionBackendParameters>("kda");
    return std::make_unique<KDAAttnBackend>(p.kernels, p.tuning, p.backends, p.lower_bound);
  });
}
namespace {
const KDAForwardArgs& arguments(const AttentionForwardArgs* raw) {
  auto* args=dynamic_cast<const KDAForwardArgs*>(raw);
  if(!args) throw std::invalid_argument("KDA requires layer parameters, pool and recurrent metadata");
  return *args;
}
at::Tensor convolve_decode(const PackageKernels& kernels, const at::Tensor& input,
    const at::Tensor& weight, const at::Tensor& state, const at::Tensor& indices, bool pdl) {
  const auto N=input.size(0), C=input.size(1), W=weight.size(1), S=state.size(2);
  if(W<2 || W>4 || S!=W-1 || state.size(1)!=C || weight.size(0)!=C)
    throw std::invalid_argument("KDA causal convolution requires matching width 2..4 and state window");
  auto x=input.unsqueeze(-1), out=at::empty_like(x);
  TritonLaunchArgs t;
  t.pointer(x).pointer(weight).none().pointer(state).none().pointer(indices).none()
      .none().none().none().none().none().pointer(out).annotated_int(static_cast<std::int32_t>(N))
      .constexpr_int(C).constexpr_int(1).constexpr_int(S).constexpr_int(state.size(0))
      .constexpr_int(x.stride(0)).constexpr_int(x.stride(1)).constexpr_int(x.stride(2))
      .constexpr_int(weight.stride(0)).constexpr_int(weight.stride(1))
      .constexpr_int(state.stride(0)).constexpr_int(state.stride(1)).constexpr_int(state.stride(2))
      .constexpr_int(indices.stride(0));
  for(int i=0;i<11;++i) t.constexpr_int(0); // intermediate-window and tree strides
  t.constexpr_int(out.stride(0)).constexpr_int(out.stride(1)).constexpr_int(out.stride(2))
      .constexpr_int(-1).constexpr_bool(false).constexpr_int(W).constexpr_bool(true)
      .constexpr_bool(true).constexpr_bool(false).constexpr_int(S==3?4:S)
      .constexpr_int(1).constexpr_bool(true).constexpr_int(256)
      .constexpr_bool(false).constexpr_bool(false).constexpr_bool(pdl);
  kernels.launch_triton("_causal_conv1d_update_kernel",t,
      pdl?"{'launch_pdl': True, 'debug': False, 'instrumentation_mode': ''}":
          "{'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(N),static_cast<std::uint32_t>((C+255)/256),1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(input.device().index()).stream()));
  return out.squeeze(-1);
}
std::vector<at::Tensor> split(const at::Tensor& qkv, const at::Tensor& state) {
  const auto H=state.size(1), V=state.size(2), K=state.size(3), T=qkv.size(0);
  if(qkv.dim()!=2 || qkv.size(1)!=H*(2*K+V))
    throw std::invalid_argument("KDA packed QKV width disagrees with recurrent descriptor");
  return {qkv.narrow(1,0,H*K).view({1,T,H,K}),
      qkv.narrow(1,H*K,H*K).view({1,T,H,K}),
      qkv.narrow(1,2*H*K,H*V).view({1,T,H,V})};
}
}

KDATrackMetadata make_kda_track_metadata(const std::vector<std::int64_t>& lens,
    const std::vector<std::int64_t>& prefix, const std::vector<std::int64_t>& seq,
    const std::vector<std::int64_t>& slots, const at::Device& device, std::int64_t chunk,
    bool flashinfer) {
  if(lens.size()!=prefix.size() || lens.size()!=seq.size() || lens.size()!=slots.size())
    throw std::invalid_argument("KDA tracking metadata has inconsistent sequence counts");
  if(chunk<=0 || chunk%32)
    throw std::invalid_argument("KDA checkpoint interval must be positive and divisible by 32");
  std::vector<std::int64_t> chunks(lens.size(),-1), rows,dst;
  std::vector<std::int64_t> starts;
  if(flashinfer) {
    starts.push_back(0);
    for(auto len:lens) {
      if(len<0) throw std::invalid_argument("KDA extend length must be nonnegative");
      starts.push_back(starts.back()+len/chunk);
    }
  }
  std::vector<std::int32_t> mapped(flashinfer?starts.back():0,-1);
  for(std::size_t i=0;i<lens.size();++i) {
    if(seq[i]<0) continue;
    auto n=seq[i]-prefix[i];
    if(n<=0 || n>lens[i] || slots[i]<=0)
      throw std::invalid_argument("KDA tracked boundary is outside the extend or has no destination slot");
    if(n%chunk) {
      chunks[i]=n/chunk;
      if(flashinfer) {
        if(chunks[i]<=0)
          throw std::invalid_argument("KDA tracked state precedes the first FlashInfer checkpoint");
        mapped[starts[i]+chunks[i]-1]=rows.size();
      }
      rows.push_back(i); dst.push_back(slots[i]);
    }
  }
  return {host_tensor(chunks,at::kLong,device),host_tensor(rows,at::kLong,device),
          host_tensor(dst,at::kLong,device),
          flashinfer?host_tensor(starts,at::kLong,device):at::Tensor(),
          flashinfer?host_tensor(mapped,at::kInt,device):at::Tensor(),chunk};
}

at::Tensor KDAAttnBackend::forward_decode(const at::Tensor& input, const at::Tensor&,
    const at::Tensor&, const RadixAttention&, ForwardBatch& forward, bool, const AttentionForwardArgs* raw) {
  const auto& a=arguments(raw);
  if(a.batch.target_verify)
    throw std::invalid_argument("KDA target verify must use the extend entry point");
  const auto& state=a.pool.kda_temporal_state(a.pool_layer);
  const auto& conv=a.pool.kda_convolution_state(a.pool_layer);
  if(input.size(0)!=a.batch.num_sequences)
    throw std::invalid_argument("KDA decode requires one token per request");
  at::Tensor out;
  if (a.fused_decode && a.fused_decode->covered(input,a.a,a.b,conv,state,
      a.batch.cache_indices,a.output_norm_gate)) {
    out=a.fused_decode->forward(input,a.a,a.b,conv,state,a.batch.cache_indices,
        a.output_norm_gate,a.dt_bias,a.output_norm_eps);
    a.output_norm_consumed=true;
  } else {
    auto qkv=convolve_decode(kernels_,input,a.conv_weight,conv.transpose(-1,-2),a.batch.cache_indices,dispatcher_.supports_pdl());
    if(!a.lower_bound) out=dispatcher_.packed_decode(qkv,a.a,a.b,a.a_log,a.dt_bias,state,a.batch.cache_indices);
    else {
      auto q=split(qkv,state);
      out=dispatcher_.decode(q[0],q[1],q[2],a.a,a.b,a.a_log,a.dt_bias,state,a.batch,a.lower_bound);
    }
  }
  if (forward.mamba_track_mask.defined() && a.pool_layer + 1 == a.pool.gdn_layer_count())
    track_mamba_states_all_layers(kernels_, a.pool, a.batch.cache_indices,
        forward.mamba_track_mask, forward.mamba_track_indices, a.batch.num_sequences);
  return out;
}

at::Tensor KDAAttnBackend::forward_extend(const at::Tensor& physical_input, const at::Tensor&,
    const at::Tensor&, const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs* raw) {
  const auto& a=arguments(raw);
  const auto& state=a.pool.kda_temporal_state(a.pool_layer);
  const auto& conv=a.pool.kda_convolution_state(a.pool_layer);
  const auto& batch=a.batch;
  // Keep MLP padding out of convolution and recurrent state, then restore the
  // physical output row count.
  const auto physical_tokens = physical_input.size(0);
  if (batch.num_tokens <= 0 || batch.num_tokens > physical_tokens)
    throw std::invalid_argument("KDA extend logical tokens exceed the physical input or are empty");
  const bool padded = batch.num_tokens < physical_tokens;
  const auto input = padded ? physical_input.narrow(0, 0, batch.num_tokens) : physical_input;
  const auto gate = padded ? a.a.reshape({physical_tokens, -1}).narrow(0, 0, batch.num_tokens) : a.a;
  const auto beta = padded ? a.b.reshape({physical_tokens, -1}).narrow(0, 0, batch.num_tokens) : a.b;
  const auto restore_rows = [&](const at::Tensor& output) {
    if (!padded) return output;
    auto shape = output.sizes().vec();
    shape[1] = physical_tokens - batch.num_tokens;
    return at::cat({output, at::zeros(shape, output.options())}, 1);
  };
  if(batch.target_verify) {
    const auto scratch_rows = batch.positional_scratch_rows.value_or(batch.num_sequences);
    if(!a.pool.speculative_reserved() || scratch_rows>a.pool.speculative_rows() ||
        batch.draft_tokens>a.pool.speculative_steps() ||
        input.size(0)!=batch.num_sequences*batch.draft_tokens)
      throw std::invalid_argument("KDA target verify requires matching speculative scratch capacity");
    const auto& packed_ring = a.pool.kda_spec_ring();
    auto ring = packed_ring.defined() ? packed_ring.layer(a.pool_layer) : KDAReplaySSMRing{};
    auto intermediate = ring.defined() ? at::Tensor() : a.pool.gdn_intermediate_temporal(a.pool_layer);
    auto raw_windows=a.pool.gdn_intermediate_convolution_windows(a.pool_layer);
    if(dispatcher_.nv_cutedsl_verify()) {
      // Target verify: the fused CuTe DSL kernel when its contract holds (it
      // owns convolution and recurrence), else the Triton chain.
      KDACuteDslVerifyInputs fused{input,gate,beta,a.conv_weight,conv,state,intermediate,raw_windows,
          batch.draft_tokens,batch.retrieve_parent_token.defined(),false,a.lower_bound};
      fused.ring=ring;
      if(a.output_norm_gate.defined() && a.output_norm_weight.defined()) {
        fused.output_norm_gate=a.output_norm_gate.narrow(0,0,batch.num_tokens);
        fused.output_norm_weight=a.output_norm_weight;
        fused.output_norm_eps=a.output_norm_eps;
      }
      if(kda_nv_cutedsl_verify_supported(dispatcher_.device_major(),fused)) {
        a.output_norm_consumed=fused.output_norm();
        return restore_rows(kda_nv_cutedsl_verify(kernels_,fused,a.a_log,a.dt_bias,batch.intermediate_indices,
            batch.cache_indices,batch.query_start_loc));
      }
    }
    auto windows=raw_windows.transpose(-1,-2);
    // The experimental fused-chain verify is off by default. Shape support
    // alone must not enable it.
    auto qkv=gdn_convolution_verify(kernels_,a.conv_weight,conv.transpose(-1,-2),
        windows,input,batch,dispatcher_.supports_pdl());
    auto q=split(qkv,state);
    return restore_rows(dispatcher_.target_verify(q[0],q[1],q[2],gate,beta,a.a_log,a.dt_bias,
        state,intermediate,batch,a.lower_bound,ring));
  }
  if(batch.track_conv_indices.defined()) {
    auto rows=input.index_select(0,batch.track_conv_indices.flatten()).view(
        {batch.track_conv_indices.size(0),conv.size(1),conv.size(2)});
    conv.index_copy_(0,batch.track_conv_dst,rows);
  }
  auto x=input.transpose(0,1), conv_out=at::empty_like(x);
  gdn_convolution_extend(kernels_,a.conv_weight,conv.transpose(-1,-2),x,conv_out,batch);
  auto q=split(conv_out.transpose(0,1),state);
  at::Tensor track;
  if(a.track && a.track->batch_rows.numel())
    track=at::empty({batch.num_sequences,state.size(1),state.size(2),state.size(3)},state.options());
  if(batch.track_ssm_h_src.defined() && batch.track_ssm_h_src.numel() && !track.defined())
    throw std::invalid_argument("KDA prefix snapshots require FP32 track metadata");
  FlashInferKDAPrefill::Checkpoints checkpoints;
  if(track.defined()) checkpoints={track,a.track->batch_rows,a.track->checkpoint_cu_starts,
      a.track->checkpoint_indices,a.track->checkpoint_interval};
  auto result=dispatcher_.extend(tuning_,q[0],q[1],q[2],gate,beta,a.a_log,a.dt_bias,state,batch,
      a.lower_bound,track,track.defined()?a.track->chunk_indices:at::Tensor(),
      track.defined()?&checkpoints:nullptr);
  if(track.defined()) state.index_copy_(0,a.track->destinations,track.index_select(0,a.track->batch_rows));
  if(batch.track_ssm_final_dst.defined() && batch.track_ssm_final_dst.numel())
    state.index_copy_(0,batch.track_ssm_final_dst,state.index_select(0,batch.track_ssm_final_src));
  return restore_rows(result.output);
}
}  // namespace qvac_grid
