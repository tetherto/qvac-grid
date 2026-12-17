#include "qvac_grid/layers/attention/kda_kernel_dispatcher.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/cuda_kernel_capabilities.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/kernels/triton_call_abi.h"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qvac_grid {
namespace {
std::int64_t ceildiv(std::int64_t a, std::int64_t b) { return (a+b-1)/b; }
std::int64_t pow2(std::int64_t n) { std::int64_t r=1; while(r<n) r*=2; return r; }
std::uint32_t u32(std::int64_t n) { return static_cast<std::uint32_t>(n); }
CUstream stream(const at::Tensor& t) {
  return reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(t.device().index()).stream());
}
std::string options(std::int64_t warps, std::int64_t stages=3, bool pdl=false) {
  return "{'num_warps': " + std::to_string(warps) + ", 'num_stages': " +
      std::to_string(stages) + (pdl?", 'launch_pdl': True":"") + ", 'debug': False, 'instrumentation_mode': ''}";
}
void validate(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& al,
    const at::Tensor& dt, const at::Tensor& state, const GatedDeltaBatch& batch) {
  if (q.dim()!=4 || q.size(0)!=1 || k.sizes()!=q.sizes() || v.dim()!=4 ||
      v.size(0)!=1 || v.size(1)!=q.size(1) || v.size(2)!=q.size(2) ||
      q.size(1)<=0 || q.size(2)<=0 || q.size(3)<=0 || q.size(3)>256 || v.size(3)<=0)
    throw std::invalid_argument("KDA requires packed [1,T,H,K] Q/K and [1,T,H,V] values, K<=256");
  const auto H=q.size(2), K=q.size(3), V=v.size(3), T=q.size(1);
  if (a.numel()!=T*H*K || b.numel()!=T*H || al.numel()!=H || dt.numel()!=H*K ||
      state.dim()!=4 || state.sizes().slice(1)!=at::IntArrayRef({H,V,K}) ||
      state.scalar_type()!=at::kFloat || al.scalar_type()!=at::kFloat ||
      dt.scalar_type()!=at::kFloat || !state.is_contiguous() ||
      batch.cache_indices.dim()!=1 || batch.cache_indices.numel()!=batch.num_sequences ||
      (batch.cache_indices.scalar_type()!=at::kInt && batch.cache_indices.scalar_type()!=at::kLong))
    throw std::invalid_argument("KDA gate, FP32 parameter/state layout or state indices mismatch");
  if ((q.scalar_type()!=at::kBFloat16 && q.scalar_type()!=at::kHalf) ||
      k.scalar_type()!=q.scalar_type() || v.scalar_type()!=q.scalar_type() ||
      a.scalar_type()!=q.scalar_type() || b.scalar_type()!=q.scalar_type())
    throw std::invalid_argument("KDA requires matching BF16 or FP16 activations");
  for (const auto& t : {q,k,v,a,b,al,dt,state,batch.cache_indices})
    if (!t.is_cuda() || t.device()!=q.device())
      throw std::invalid_argument("KDA inputs must share a CUDA device");
}
void validate_verify(const at::Tensor& state, const at::Tensor& intermediate,
    const GatedDeltaBatch& batch, const KDAReplaySSMRing& ring = {}) {
  if(!batch.target_verify || batch.draft_tokens<=0 ||
      !batch.query_start_loc.defined() || batch.query_start_loc.numel()!=batch.num_sequences+1 ||
      !batch.intermediate_indices.defined() || batch.intermediate_indices.numel()!=batch.num_sequences ||
      batch.intermediate_indices.device()!=state.device() ||
      batch.query_start_loc.device()!=state.device())
    throw std::invalid_argument("KDA verify requires device query and scratch indices");
  if (ring.defined()) {
    TORCH_CHECK(!batch.retrieve_parent_token.defined() && ring.raw_v.size(-2)>=batch.draft_tokens,
        "KDA replay requires a linear verify window within the ring length");
    return;
  }
  if (intermediate.dim()!=5 || intermediate.size(1)<batch.draft_tokens ||
      intermediate.sizes().slice(2)!=state.sizes().slice(1) ||
      intermediate.scalar_type()!=at::kFloat || !intermediate.is_contiguous() ||
      intermediate.device()!=state.device())
    throw std::invalid_argument("KDA verify requires per-token FP32 scratch and device query/scratch indices");
}
}

KDAKernelDispatcher::KDAKernelDispatcher(const PackageKernels& kernels, LinearAttnBackends b,
    std::optional<double> lower)
    : kernels_(kernels), pdl_(cuda_arch_supports_pdl(kernels.device_index())) {
  require_triton_call_abi(kernels, "fused_sigmoid_gating_delta_rule_update_kernel", "tuple_ring_v1");
  // Verify nv_cutedsl keeps the Triton verify kernel and routes
  // contract-satisfying calls to the fused CuTe DSL kernel.
  for (const auto& mode : {std::pair{"decode",b.decode}, {"prefill",b.prefill}, {"verify",b.verify}})
    if (mode.second!="triton" && !(mode.first==std::string_view("prefill") && mode.second=="flashinfer") &&
        !(mode.first==std::string_view("verify") && mode.second=="nv_cutedsl"))
      throw std::invalid_argument("KDA " + std::string(mode.first) + " backend is not implemented: " + mode.second);
  nv_cutedsl_verify_ = b.verify=="nv_cutedsl";
  if (nv_cutedsl_verify_) {
    if (!kernels.runtime_compile_enabled())
      throw std::invalid_argument("KDA verify backend nv_cutedsl requires a runtime-compile-enabled kernel package");
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&device_major_, cudaDevAttrComputeCapabilityMajor,
                                          kernels.device_index()));
  }
  if (b.prefill=="flashinfer") {
    if (!lower) throw std::invalid_argument("FlashInfer KDA prefill requires a safe-gate lower bound");
    prefill_lower_bound_=lower;
    prefill_=std::make_shared<FlashInferKDAPrefill>(kernels,*lower);
  }
}

at::Tensor KDAKernelDispatcher::decode(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& al, const at::Tensor& dt, const at::Tensor& state,
    const GatedDeltaBatch& batch, std::optional<double> lower) const {
  validate(q,k,v,a,b,al,dt,state,batch);
  if (batch.target_verify) throw std::invalid_argument("KDA target verify belongs to speculative state integration");
  const auto T=q.size(1), H=q.size(2), K=q.size(3), V=v.size(3), N=batch.num_sequences;
  if (!batch.query_start_loc.defined() || batch.query_start_loc.numel()!=N+1)
    throw std::invalid_argument("KDA decode requires query_start_loc for every sequence");
  // input_guard on the fused recurrence preserves token strides in q/k/v.
  const auto gate=a.reshape({T,H*K}), beta=b.reshape({T,H});
  auto out=at::empty({1,1,T,H,V},q.options());
  const auto BV=std::min<std::int64_t>(pow2(V),32);
  TritonLaunchArgs x;
  x.pointer(al).pointer(gate).pointer(dt).float32(1).float32(20).float32(lower.value_or(0))
      .pointer(q).pointer(k).pointer(v).pointer(beta).pointer(out)
      .pointer(state).pointer(batch.cache_indices).integer(state.stride(0))
      .pointer(batch.query_start_loc).none().none().integer(0)
      .none().constexpr_int(0).constexpr_int(0)
      .float32(std::pow(static_cast<double>(K),-0.5)).integer(T,false)
      .integer(gate.stride(0)).integer(q.stride(1)).integer(k.stride(1))
      .integer(v.stride(1)).integer(beta.stride(0))
      .constexpr_int(pow2(T)).constexpr_int(1).constexpr_int(H).constexpr_int(H)
      .constexpr_int(K).constexpr_int(V).constexpr_int(pow2(K)).constexpr_int(BV)
      .constexpr_bool(true).constexpr_bool(true).constexpr_bool(true)
      .constexpr_bool(true).constexpr_bool(lower.has_value()).constexpr_bool(false)
      .constexpr_bool(false).constexpr_bool(false)
      .none().none().none().none().constexpr_int(0).constexpr_int(0).constexpr_int(0)
      .constexpr_int(0).constexpr_int(0).constexpr_bool(false);
  // The kernel takes request-ring arguments before the launch-grid flags; the
  // per-step scratch path uses no ReplaySSM ring.
  x.none().constexpr_bool(false);
  x.constexpr_bool(true)
      .constexpr_bool(pdl_).constexpr_bool(false).constexpr_bool(false);
  // Tuple-verify outputs (u, k, g, CACHE_U_TUPLES) are GDN-only.
  x.none().none().none().constexpr_bool(false);
  kernels_.launch_triton("fused_sigmoid_gating_delta_rule_update_kernel",x,options(1,3,pdl_),
      {u32(ceildiv(V,BV)),u32(N),u32(H)},stream(q));
  return out.squeeze(0);
}

at::Tensor KDAKernelDispatcher::target_verify(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& al, const at::Tensor& dt, const at::Tensor& state,
    const at::Tensor& intermediate, const GatedDeltaBatch& batch,
    std::optional<double> lower, const KDAReplaySSMRing& ring) const {
  validate(q,k,v,a,b,al,dt,state,batch);
  validate_verify(state,intermediate,batch,ring);
  const auto T=q.size(1), H=q.size(2), K=q.size(3), V=v.size(3), N=batch.num_sequences;
  const auto gate=a.reshape({T,H*K}), beta=b.reshape({T,H});
  auto out=at::empty({1,1,T,H,V},q.options());
  // The CUDA KDA recurrent launch config; the SM90 narrow-tile override is
  // GDN-only.
  const auto BV=std::min<std::int64_t>(pow2(V),32);
  TritonLaunchArgs x;
  x.pointer(al).pointer(gate).pointer(dt).float32(1).float32(20).float32(lower.value_or(0))
      .pointer(q).pointer(k).pointer(v).pointer(beta).pointer(out)
      .pointer(state).pointer(batch.cache_indices).integer(state.stride(0))
      .pointer(batch.query_start_loc);
  if (ring.defined()) x.none();
  else x.pointer(intermediate);
  x.pointer(batch.intermediate_indices).integer(ring.defined() ? batch.draft_tokens : intermediate.size(1));
  if(batch.retrieve_parent_token.defined())
    x.pointer(batch.retrieve_parent_token).constexpr_int(batch.retrieve_parent_token.stride(0))
        .constexpr_int(batch.retrieve_parent_token.stride(1));
  else x.none().constexpr_int(0).constexpr_int(0);
  x.float32(std::pow(static_cast<double>(K),-0.5)).integer(T,false)
      .integer(gate.stride(0)).integer(q.stride(1)).integer(k.stride(1))
      .integer(v.stride(1)).integer(beta.stride(0))
      .constexpr_int(pow2(T)).constexpr_int(1).constexpr_int(H).constexpr_int(H)
      .constexpr_int(K).constexpr_int(V).constexpr_int(pow2(K)).constexpr_int(BV)
      .constexpr_bool(true).constexpr_bool(true).constexpr_bool(true)
      .constexpr_bool(true).constexpr_bool(lower.has_value()).constexpr_bool(true)
      .constexpr_bool(!ring.defined()).constexpr_bool(batch.retrieve_parent_token.defined());
  if (ring.defined()) {
    x.pointer(ring.raw_v).pointer(ring.raw_k).pointer(ring.gate).pointer(ring.beta)
        .constexpr_int(ring.raw_v.stride(0)).constexpr_int(ring.raw_k.stride(0))
        .constexpr_int(ring.gate.stride(0)).constexpr_int(ring.beta.stride(0))
        .constexpr_int(ring.raw_v.size(-2)).constexpr_bool(true)
        .pointer(batch.intermediate_indices).constexpr_bool(true);
  } else {
    x.none().none().none().none().constexpr_int(0).constexpr_int(0).constexpr_int(0)
        .constexpr_int(0).constexpr_int(0).constexpr_bool(false).none().constexpr_bool(false);
  }
  x.constexpr_bool(true)
      .constexpr_bool(pdl_).constexpr_bool(false).constexpr_bool(false);
  // Tuple-verify outputs (u, k, g, CACHE_U_TUPLES) are GDN-only.
  x.none().none().none().constexpr_bool(false);
  kernels_.launch_triton("fused_sigmoid_gating_delta_rule_update_kernel",x,
      options(1,3,pdl_),{u32(ceildiv(V,BV)),u32(N),u32(H)},stream(q));
  return out.squeeze(0);
}

at::Tensor KDAKernelDispatcher::fused_chain_verify(const at::Tensor& qkv,
    const at::Tensor& weight, const at::Tensor& conv, const at::Tensor& windows,
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& al,
    const at::Tensor& dt, const at::Tensor& state, const at::Tensor& intermediate,
    const GatedDeltaBatch& batch, std::optional<double> lower) const {
  const auto H=state.size(1), V=state.size(2), K=state.size(3), T=qkv.size(0);
  if(qkv.dim()!=2 || qkv.size(1)!=H*(2*K+V) || qkv.stride(1)!=1 ||
      weight.sizes()!=at::IntArrayRef({qkv.size(1),4}) || weight.stride(1)!=1 ||
      batch.draft_tokens<3 || T!=batch.num_sequences*batch.draft_tokens || (K&(K-1)) ||
      batch.retrieve_next_token.defined() || batch.retrieve_next_sibling.defined() ||
      batch.retrieve_parent_token.defined() ||
      conv.dim()!=3 || conv.size(1)!=qkv.size(1) || conv.size(2)!=3 || conv.stride(1)!=1 ||
      windows.dim()!=4 || windows.size(1)<batch.draft_tokens ||
      windows.size(2)!=qkv.size(1) || windows.size(3)!=3 ||
      conv.scalar_type()!=qkv.scalar_type() || windows.scalar_type()!=qkv.scalar_type() ||
      weight.device()!=qkv.device() || conv.device()!=qkv.device() || windows.device()!=qkv.device())
    throw std::invalid_argument("KDA fused verify requires a dense width-4 chain, token-major windows and power-of-two K");
  auto q=qkv.narrow(1,0,H*K).view({1,T,H,K});
  auto k=qkv.narrow(1,H*K,H*K).view({1,T,H,K});
  auto v=qkv.narrow(1,2*H*K,H*V).view({1,T,H,V});
  validate(q,k,v,a,b,al,dt,state,batch);
  validate_verify(state,intermediate,batch);
  const auto gate=a.reshape({T,H*K}), beta=b.reshape({T,H});
  if(gate.stride(-1)!=1 || beta.stride(-1)!=1)
    throw std::invalid_argument("KDA fused verify requires contiguous gate channels");
  auto out=at::empty({1,T,H,V},qkv.options());
  const auto BV=std::min<std::int64_t>(pow2(V),4);
  TritonLaunchArgs x;
  x.pointer(qkv).pointer(weight).pointer(weight).pointer(conv).pointer(batch.cache_indices)
      .pointer(windows).pointer(batch.intermediate_indices).pointer(gate).pointer(beta)
      .pointer(al).pointer(dt);
  if(lower) x.float32(*lower); else x.none();
  x.float32(1).float32(20).pointer(state).pointer(batch.cache_indices).pointer(intermediate)
      .pointer(out).float32(std::pow(static_cast<double>(K),-0.5)).integer(intermediate.size(1))
      .integer(qkv.stride(0)).integer(weight.stride(0)).integer(conv.stride(0)).integer(conv.stride(2))
      .integer(windows.stride(0)).integer(windows.stride(1)).integer(windows.stride(2)).integer(windows.stride(3))
      .integer(gate.stride(0)).integer(beta.stride(0))
      .constexpr_int(batch.draft_tokens).constexpr_int(4).constexpr_int(H).constexpr_int(H)
      .constexpr_int(K).constexpr_int(V).constexpr_int(K).constexpr_int(BV)
      .constexpr_bool(false).constexpr_bool(true).constexpr_bool(lower.has_value())
      .constexpr_bool(true).constexpr_bool(true).constexpr_bool(false).constexpr_bool(pdl_)
      .none().none().none().none().constexpr_int(0).constexpr_int(0).constexpr_int(0)
      .constexpr_int(0).constexpr_int(0).constexpr_bool(false);
  kernels_.launch_triton("fused_kda_conv_gating_verify_kernel",x,options(4,3,pdl_),
      {u32(ceildiv(V,BV)),u32(batch.num_sequences*H),1},stream(qkv));
  return out;
}

at::Tensor KDAKernelDispatcher::packed_decode(const at::Tensor& qkv,
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& al,
    const at::Tensor& dt, const at::Tensor& state, const at::Tensor& indices) const {
  const auto B=qkv.size(0), H=state.size(1), V=state.size(2), K=state.size(3);
  if (qkv.dim()!=2 || qkv.size(1)!=H*(2*K+V) || qkv.stride(1)!=1)
    throw std::invalid_argument("KDA packed decode requires contiguous QKV channels");
  auto q=qkv.narrow(1,0,H*K).view({1,B,H,K});
  auto k=qkv.narrow(1,H*K,H*K).view({1,B,H,K});
  auto v=qkv.narrow(1,2*H*K,H*V).view({1,B,H,V});
  auto batch=GatedDeltaBatch::decode_step(indices);
  validate(q,k,v,a,b,al,dt,state,batch);
  auto gate=a.reshape({B,H*K}), beta=b.reshape({B,H});
  auto out=at::empty({B,1,H,V},qkv.options());
  // Shape/layout selection shared by every KDA consumer; the package supplies
  // the specialization.
  if (B>=8 && K==128 && V==128 && qkv.scalar_type()==at::kBFloat16 &&
      indices.scalar_type()==at::kInt && indices.is_contiguous() &&
      gate.stride(-1)==1 && beta.stride(-1)==1) {
    const auto operation=std::string("kda_packed_decode_8_")+(pdl_?"true":"false");
    tvm_ffi_call(kernels_.tvm_function(operation,"run"),qkv.device(),
        qkv,gate,beta,al.reshape({-1}),dt.reshape({-1}),out.view({B,H,V}),state,indices,
        std::pow(static_cast<double>(K),-0.5),0.0,false,H);
    return out.transpose(0,1);
  }
  const auto BV=std::min<std::int64_t>(pow2(V),32);
  TritonLaunchArgs x;
  x.pointer(qkv).pointer(gate).pointer(beta).pointer(al).pointer(dt).none()
      .pointer(out).pointer(state).pointer(state).pointer(indices)
      .float32(std::pow(static_cast<double>(K),-0.5))
      .constexpr_int(qkv.stride(0)).constexpr_int(gate.stride(0)).constexpr_int(beta.stride(0))
      .constexpr_int(state.stride(0)).constexpr_int(state.stride(0)).constexpr_int(indices.stride(0))
      .constexpr_int(H).constexpr_int(H).constexpr_int(K).constexpr_int(V)
      .constexpr_int(pow2(K)).constexpr_int(BV).constexpr_float(20)
      .constexpr_bool(true).constexpr_bool(false);
  kernels_.launch_triton("fused_recurrent_kda_packed_decode_kernel",x,options(1),
      {u32(ceildiv(V,BV)),u32(B),u32(H)},stream(qkv));
  return out.transpose(0,1);
}

KDAOutput KDAKernelDispatcher::extend(const AutotuneTable& tuning,
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& al,
    const at::Tensor& dt, const at::Tensor& state, const GatedDeltaBatch& batch,
    std::optional<double> lower, const at::Tensor& track, const at::Tensor& track_idx,
    const FlashInferKDAPrefill::Checkpoints* checkpoints,
    std::optional<std::int64_t> kernel_selection_chunks) const {
  validate(q,k,v,a,b,al,dt,state,batch);
  const auto T=q.size(1), H=q.size(2), K=q.size(3), V=v.size(3), NT=batch.num_chunks_64;
  // An all-single-token extend uses Triton; FlashInfer's grouped recurrence
  // requires a BF16 state pool.
  if (prefill_ && T>std::max<std::int64_t>(batch.num_sequences,1)) {
    if (lower!=prefill_lower_bound_ || (track.defined() && !checkpoints))
      throw std::invalid_argument("FlashInfer KDA prefill requires its configured gate and mapped checkpoints");
    return {prefill_->forward(q,k,v,a.reshape({1,T,H,K}),b.reshape({1,T,H}),al,dt,state,
        batch.cache_indices,batch.query_start_loc,checkpoints),{}};
  }
  if (!batch.chunk_indices_64.defined() || !batch.chunk_offsets_64.defined() || NT<=0)
    throw std::invalid_argument("KDA extend requires shared chunk indices and offsets");
  if (track.defined()!=track_idx.defined() || (track.defined() &&
      (track.scalar_type()!=at::kFloat || track.sizes()!=at::IntArrayRef({batch.num_sequences,H,V,K}) ||
       track_idx.numel()!=batch.num_sequences)))
    throw std::invalid_argument("KDA tracking requires FP32 per-sequence snapshots and chunk indices");
  const auto cfg=[&](const char* kernel,const char* field,std::vector<std::int64_t> key) {
    return tuning.triton_config(kernel,field,key);
  };
  const auto tuned_options=[&](const char* kernel,const std::vector<std::int64_t>& key) {
    return options(cfg(kernel,"num_warps",key),cfg(kernel,"num_stages",key));
  };
  const auto launch=[&](const char* name,TritonLaunchArgs& args,const std::string& opts,
                       std::array<std::uint32_t,3> grid) { kernels_.launch_triton(name,args,opts,grid,stream(q)); };
  const auto normalize=[&](const at::Tensor& input) {
    auto rows=input.contiguous().view({-1,K}), out=at::empty_like(rows);
    TritonLaunchArgs x; x.pointer(rows).pointer(out).float32(1e-6).integer(rows.size(0),false)
        .constexpr_int(K).constexpr_int(16).constexpr_int(pow2(K));
    launch("l2norm_fwd_kernel",x,options(8),{u32(ceildiv(rows.size(0),16)),1,1});
    return out.view(input.sizes());
  };
  const auto qn=normalize(q), kn=normalize(k), value=v.contiguous();
  const auto gate=a.reshape({1,T,H,K}).contiguous(), beta=b.reshape({1,T,H});
  auto g=at::empty(gate.sizes(),gate.options().dtype(at::kFloat));
  auto betaf=at::empty(beta.sizes(),beta.options().dtype(at::kFloat));
  {
    const char* name="kda_gate_chunk_cumsum_vector_kernel";
    const std::vector<std::int64_t> key{H,K,64,1,1};
    auto BS=cfg(name,"BS",key);
    TritonLaunchArgs x;
    x.pointer(gate).pointer(al).pointer(dt).pointer(g).float32(1.4426950216293335)
        .pointer(batch.query_start_loc).pointer(batch.chunk_indices_64);
    if(lower) x.float32(*lower); else x.none();
    x.pointer(beta).pointer(betaf).constexpr_int(0).constexpr_int(beta.stride(1))
        .constexpr_int(beta.stride(2)).integer(T,false).constexpr_int(H).constexpr_int(K)
        .constexpr_int(64).constexpr_int(BS).constexpr_bool(true).constexpr_bool(true)
        .constexpr_bool(true).constexpr_bool(true).constexpr_bool(lower.has_value());
    launch(name,x,tuned_options(name,key),{u32(ceildiv(K,BS)),u32(NT),u32(H)});
  }
  const auto selection_chunks = kernel_selection_chunks.value_or(NT);
  const bool fused = selection_chunks * H <= 256;
  auto Aqk=fused ? at::zeros({1,T,H,64},q.options()) : at::empty({1,T,H,64},q.options());
  auto Akkd=at::empty({1,T,H,16},g.options());
  // The large-grid diagonal selection is distinct for safe gates.
  // The token-parallel unsafegate path is not interchangeable numerically.
  if(!fused && !lower) {
    const char* name="chunk_kda_fwd_kernel_intra_token_parallel";
    const std::vector<std::int64_t> key{K,H};
    const auto BH=cfg(name,"BH",key);
    TritonLaunchArgs x;
    x.pointer(qn).pointer(kn).pointer(g).pointer(betaf).pointer(Aqk).pointer(Akkd)
        .float32(std::pow(static_cast<double>(K),-0.5)).pointer(batch.query_start_loc)
        .integer(batch.num_sequences).integer(T,false).constexpr_int(H).constexpr_int(K)
        .constexpr_int(64).constexpr_int(16).constexpr_int(pow2(K)).constexpr_int(BH).constexpr_bool(true);
    launch(name,x,tuned_options(name,key),{u32(T),u32(ceildiv(H,BH)),1});
  }
  if(!fused && lower) {
    const char* name="chunk_kda_fwd_kernel_intra_sub_chunk";
    const std::vector<std::int64_t> key{64,16};
    TritonLaunchArgs x;
    x.pointer(qn).pointer(kn).pointer(g).pointer(betaf).pointer(Aqk).pointer(Akkd)
        .float32(std::pow(static_cast<double>(K),-0.5))
        .pointer(batch.query_start_loc).pointer(batch.chunk_indices_64).integer(T,false)
        .constexpr_int(H).constexpr_int(K).constexpr_int(64).constexpr_int(16)
        .constexpr_int(pow2(K)).constexpr_bool(true).constexpr_bool(true);
    launch(name,x,tuned_options(name,key),{u32(NT),4,u32(H)});
  }
  auto w=at::empty_like(kn), u=at::empty_like(value), kg=at::empty_like(kn);
  auto Akk=fused ? kn : at::zeros({1,T,H,64},q.options());
  {
    const char* name="chunk_kda_fwd_kernel_inter_solve_fused";
    const std::vector<std::int64_t> key{H,K,16,fused?V:0,fused,fused};
    const auto BK=cfg(name,"BK",key), BV=cfg(name,"BV",key);
    TritonLaunchArgs x;
    x.pointer(qn).pointer(kn).pointer(g).pointer(betaf).pointer(Aqk).pointer(Akkd)
        .pointer(Akk).float32(std::pow(static_cast<double>(K),-0.5))
        .pointer(fused?value:kn).pointer(fused?w:kn).pointer(fused?u:kn).pointer(fused?kg:kn)
        .pointer(batch.query_start_loc).pointer(batch.chunk_indices_64).integer(T,false)
        .constexpr_int(H).constexpr_int(K).constexpr_int(fused?V:0).constexpr_int(64)
        .constexpr_int(16).constexpr_int(BK).constexpr_int(BV).constexpr_bool(true)
        .constexpr_bool(lower.has_value()).constexpr_bool(fused).constexpr_bool(fused);
    launch(name,x,tuned_options(name,key),{u32(NT),u32(H),1});
  }
  if(!fused) {
    // The recompute-w/u launch config is fixed on SM90 for K=V=128; other
    // configurations use the recorded autotuner result.
    const char* name="_recompute_w_u_fwd_kernel";
    const std::vector<std::int64_t> key{H,K,V,64,1};
    const auto BK=cfg(name,"BK",key), BV=cfg(name,"BV",key);
    TritonLaunchArgs x;
    x.pointer(kn).pointer(kg).pointer(value).pointer(betaf).pointer(w).pointer(u)
        .pointer(Akk).pointer(g).pointer(batch.query_start_loc).pointer(batch.chunk_indices_64)
        .integer(T,false).constexpr_int(H).constexpr_int(K).constexpr_int(V).constexpr_int(64)
        .constexpr_int(BK).constexpr_int(BV).constexpr_bool(true).constexpr_bool(true)
        .constexpr_string("ieee");
    launch(name,x,tuned_options(name,key),{u32(NT),u32(H),1});
  }
  auto h=at::empty({1,NT,H,V,K},q.options()), vn=at::empty_like(u);
  {
    const auto bucket = selection_chunks <= 32 ? 0 : selection_chunks <= 128 ? 1 : 2;
    TritonLaunchArgs x;
    x.pointer(kg).pointer(u).pointer(w).pointer(vn).none().pointer(g).pointer(h)
        .pointer(state).pointer(batch.cache_indices).integer(state.stride(0))
        .pointer(batch.query_start_loc).pointer(batch.chunk_offsets_64);
    if(track.defined()) x.pointer(track).pointer(track_idx); else x.none().none();
    x.integer(track.defined()?track.stride(0):0).integer(T,false)
        .constexpr_int(H).constexpr_int(H).constexpr_int(K).constexpr_int(V).constexpr_int(64)
        .constexpr_int(32).constexpr_bool(false).constexpr_bool(true).constexpr_bool(true)
        .constexpr_bool(true).constexpr_bool(true).constexpr_bool(true).constexpr_int(bucket)
        .constexpr_bool(true).constexpr_bool(track.defined());
    launch("chunk_gated_delta_rule_fwd_kernel_h_blockdim64",x,options(4,2),
        {u32(ceildiv(V,32)),u32(batch.num_sequences*H),1});
  }
  {
    const char* name="chunk_gla_fwd_kernel_o";
    const std::vector<std::int64_t> key{64,1};
    const auto BK=cfg(name,"BK",key), BV=cfg(name,"BV",key);
    TritonLaunchArgs x;
    x.pointer(qn).pointer(vn).pointer(g).pointer(h).pointer(value).pointer(Aqk)
        .pointer(batch.query_start_loc).pointer(batch.chunk_indices_64)
        .float32(std::pow(static_cast<double>(K),-0.5)).integer(T,false)
        .constexpr_int(H).constexpr_int(K).constexpr_int(V).constexpr_int(64)
        .constexpr_int(BK).constexpr_int(BV).constexpr_bool(true);
    launch(name,x,tuned_options(name,key),{u32(ceildiv(V,BV)),u32(NT),u32(H)});
  }
  return {value,h};
}
}  // namespace qvac_grid
