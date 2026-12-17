#include "qvac_grid/models/deepseek_v4/deepseek_v4_hyperconnection.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <sstream>
namespace qvac_grid {
namespace {
constexpr auto normal_options="{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}";
std::int64_t pow2(std::int64_t n) { std::int64_t p=1; while(p<n) p*=2; return p; }
}
DeepseekHcStreamPolicy deepseek_parse_hc_stream_policy(
    std::string_view payload,std::string_view upstream,bool compensated) {
  if(!compensated)return {};
  const auto p=json::parse(payload);
  if(p.at("format_version").integer()!=1 || p.at("upstream_commit").string()!=upstream ||
     p.at("backend").string()!="hc_mix_stats_bf16x3")
    throw std::invalid_argument("unsupported HC stats-stream package policy");
  DeepseekHcStreamPolicy policy{p.at("decode_max_rows").integer(),p.at("target_verify_max_rows").integer()};
  if(policy.decode_max_rows<0 || policy.verify_max_rows<0 || !policy.enabled())
    throw std::invalid_argument("invalid HC stats-stream package row limits");
  return policy;
}
const DeepseekHcProjectionPolicy::Range* DeepseekHcProjectionPolicy::select(std::int64_t rows) const {
  for(const auto& range:ranges)
    if(rows>=range.min_rows && (range.max_rows<0 || rows<=range.max_rows))return &range;
  return nullptr;
}
bool DeepseekHcProjectionPolicy::uses(Backend backend) const {
  return std::any_of(ranges.begin(),ranges.end(),[&](const Range& r){return r.backend==backend;});
}
DeepseekHcProjectionPolicy DeepseekHcProjectionPolicy::hopper() {
  // BLOCK_M 64 for 32..4095 rows, 128 above.
  return {{{Backend::bf16x3,32,4095,64},{Backend::bf16x3,4096,65536,128}},false};
}
DeepseekHcProjectionPolicy deepseek_parse_hc_projection_policy(
    std::string_view payload,std::string_view upstream) {
  const auto p=json::parse(payload);
  if(p.at("format_version").integer()!=1 || p.at("upstream_commit").string()!=upstream)
    throw std::invalid_argument("unsupported HC projection package policy");
  DeepseekHcProjectionPolicy policy;
  policy.plain_fused_sinkhorn=p.at("plain_fused_sinkhorn").boolean();
  if(p.object().contains("fused_combine_all_rows"))
    policy.fused_combine_all_rows=p.at("fused_combine_all_rows").boolean();
  std::int64_t previous_max=31;
  for(const auto& item:p.at("ranges").array()) {
    DeepseekHcProjectionPolicy::Range range;
    const auto& backend=item.at("backend").string();
    if(backend=="hc_mix_stats_bf16x3")range.backend=DeepseekHcProjectionPolicy::Backend::bf16x3;
    else if(backend=="deepgemm_tf32_hc_prenorm")range.backend=DeepseekHcProjectionPolicy::Backend::deepgemm_tf32;
    else throw std::invalid_argument("unknown HC projection backend "+backend);
    range.min_rows=item.at("min_rows").integer();
    range.max_rows=item.object().contains("max_rows") ? item.at("max_rows").integer() : -1;
    if(range.backend==DeepseekHcProjectionPolicy::Backend::bf16x3) {
      range.block_m=item.at("block_m").integer();
      if(item.object().contains("slices"))range.slices=item.at("slices").integer();
    }
    // Ranges start at 32 rows, do not overlap and place any unbounded range last.
    if(previous_max<0 || range.min_rows<=previous_max || range.min_rows<32 ||
       (range.max_rows>=0 && range.max_rows<range.min_rows) ||
       (range.backend==DeepseekHcProjectionPolicy::Backend::bf16x3 && range.block_m!=64 && range.block_m!=128) ||
       (range.slices!=16 && range.slices!=64))
      throw std::invalid_argument("invalid HC projection package policy ranges");
    previous_max=range.max_rows;
    policy.ranges.push_back(range);
  }
  return policy;
}
at::Tensor deepseek_hc_final_norm(const PackageKernels& kernels,DeepseekAotOps& ops,
    const DeepseekHcState& state,const at::Tensor& norm,double eps) {
  const auto& x=state.residual; const auto& pre=state.pre;
  if(x.dim()!=3 || !x.is_cuda() || !x.is_contiguous() || x.scalar_type()!=at::kBFloat16 ||
     x.get_device()!=kernels.device_index() || !pre.defined() || pre.device()!=x.device() ||
     pre.scalar_type()!=at::kFloat || pre.sizes()!=at::IntArrayRef({x.size(0),x.size(1)}) ||
     pre.stride(1)!=1 || norm.device()!=x.device() || norm.scalar_type()!=at::kBFloat16 ||
     !norm.is_contiguous() || norm.sizes()!=at::IntArrayRef({x.size(2)}) ||
     !std::isfinite(eps) || eps<=0)
    throw std::invalid_argument("invalid V4.1 final residual read");
  c10::cuda::CUDAGuard guard(x.device());
  const auto m=x.size(0),hc=x.size(1),h=x.size(2);
  auto out=at::empty({m,h},x.options());
  if(!m) return out;
  TritonLaunchArgs a;
  a.pointer(x).pointer(pre).pointer(out).integer(h).integer(x.stride(0)).integer(pre.stride(0))
      .integer(pre.stride(1)).integer(out.stride(0)).constexpr_int(hc).constexpr_int(1024);
  kernels.launch_triton("_mhc_combine_kernel",a,normal_options,
      {static_cast<std::uint32_t>(m),static_cast<std::uint32_t>((h+1023)/1024),1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
  return qvac_grid::rms_norm(ops.kernels(), out,norm,eps);
}
DeepseekV4Hyperconnection::DeepseekV4Hyperconnection(
    const PackageKernels& kernels, DeepseekAotOps& ops, at::Tensor fn,
    at::Tensor scale, at::Tensor base, at::Tensor norm,
    DeepseekHyperconnectionParams p, bool compensated, bool fused, bool split)
    : kernels_(&kernels),ops_(&ops),fn_(std::move(fn)),scale_(std::move(scale)),
      base_(std::move(base)),norm_(std::move(norm)),params_(p),
      fused_combine_(fused),split_post_(split) {
  const auto k=p.hc_mult*p.hidden_size, mix=(2+p.hc_mult)*p.hc_mult;
  if (p.hc_mult<=0 || p.hidden_size<=0 || k%64 || p.sinkhorn_iters<=0 || p.post_mult_value!=2.0 ||
      !std::isfinite(p.hc_eps) || p.hc_eps<=0 || !std::isfinite(p.rms_norm_eps) || p.rms_norm_eps<=0 ||
      fn_.sizes()!=at::IntArrayRef({mix,k}) || scale_.sizes()!=at::IntArrayRef({3}) ||
      base_.sizes()!=at::IntArrayRef({mix}) || norm_.sizes()!=at::IntArrayRef({p.hidden_size}))
    throw std::invalid_argument("invalid pre-from-previous hyperconnection parameters");
  for (const auto& t:{fn_,scale_,base_,norm_})
    if (!t.is_cuda() || t.get_device()!=kernels.device_index() || !t.is_contiguous() ||
        t.scalar_type()!=(t.is_same(norm_) ? at::kBFloat16 : at::kFloat))
      throw std::invalid_argument("invalid hyperconnection parameter dtype/device/strides");
  // These two kernels have a fixed ABI; capability selection must
  // come from the package, and a mismatched capability is rejected.
  if ((fused && (p.hc_mult!=4 || p.hidden_size!=5120)) || (split && p.hc_mult!=4))
    throw std::invalid_argument("HC package capability does not cover checkpoint dimensions");
  projection_policy_=DeepseekHcProjectionPolicy::hopper();
  for(const auto& record:kernels.package()->manifest().data_files())
    if(record.name=="mhc_projection_policy") {
      const auto path=kernels.package()->artifact_path_for_data(record);
      if(sha256_file(path)!=record.sha256)throw std::runtime_error("HC projection policy SHA-256 mismatch");
      std::ifstream file(path);std::ostringstream text;text<<file.rdbuf();
      projection_policy_=deepseek_parse_hc_projection_policy(text.str(),
          kernels.package()->manifest().upstream_commit());
    }
  // Without compensation, use the plain projection with the architecture's
  // Sinkhorn reduction policy.
  if (!compensated) projection_policy_.ranges.clear();
  if (compensated) {
    if (k%(16*64)) throw std::invalid_argument("compensated HC projection requires K divisible by 1024");
    using Backend=DeepseekHcProjectionPolicy::Backend;
    for(const auto& range:projection_policy_.ranges)
      if(range.backend==Backend::bf16x3 && k%(range.slices*64))
        throw std::invalid_argument("bf16x3 HC projection requires K divisible by slices*64");
    if(projection_policy_.uses(Backend::bf16x3)) {
      parts_[0]=fn_.to(at::kBFloat16);
      auto remainder=fn_-parts_[0].to(at::kFloat);
      parts_[1]=remainder.to(at::kBFloat16);
      parts_[2]=(remainder-parts_[1].to(at::kFloat)).to(at::kBFloat16);
    }
    if(projection_policy_.uses(Backend::deepgemm_tf32)) {
      // Clear the low 13 mantissa bits to obtain the TF32-exact high part.
      tf32_parts_[0]=at::bitwise_and(fn_.view(at::kInt),-8192).view(at::kFloat);
      tf32_parts_[1]=(fn_-tf32_parts_[0]).contiguous();
    }
    // The selected package declares this backend's stream envelope. Legacy
    // packages and other projection backends retain unsupported/default-zero.
    for(const auto& record:kernels.package()->manifest().data_files())
      if(record.name=="mhc_stream_policy") {
        const auto path=kernels.package()->artifact_path_for_data(record);
        if(sha256_file(path)!=record.sha256)throw std::runtime_error("HC stream policy SHA-256 mismatch");
        std::ifstream file(path);std::ostringstream text;text<<file.rdbuf();
        stream_policy_=deepseek_parse_hc_stream_policy(text.str(),
            kernels.package()->manifest().upstream_commit(),compensated);
      }
  }
}
void DeepseekV4Hyperconnection::check_residual(const at::Tensor& x) const {
  if(normal_)throw std::logic_error("DeepSeek boundary does not use pre-from-previous coefficients");
  if (!x.is_cuda() || x.device()!=fn_.device() || x.scalar_type()!=at::kBFloat16 ||
      !x.is_contiguous() || x.dim()!=3 || x.size(1)!=params_.hc_mult ||
      x.size(2)!=params_.hidden_size || x.size(0)>std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("invalid pre-from-previous HC residual");
}
DeepseekHcTriplet DeepseekV4Hyperconnection::mix_stats(const at::Tensor& x,
    std::optional<c10::cuda::CUDAStream> stats_stream,std::int64_t parent_rows) const {
  check_residual(x);
  if(stats_stream) {
    const auto main_stream=c10::cuda::getCurrentCUDAStream(x.get_device());
    // x's use on the stats stream is not recorded (no x.record_stream): the
    // caller's join (stats stream -> x's stream before x is released) already
    // orders any reuse of x's block. Under CUDA graph capture the allocator
    // defers every block with a recorded use until capture ends, so a
    // recorded use would keep each sublayer's residual alive for the whole
    // graph (about 1.2 GiB per rank in a 512-row V4.1 verify graph).
    c10::cuda::CUDAStreamGuard guard(*stats_stream);
    auto stats=mix_stats(x,{},parent_rows);
    for(const auto& tensor:{stats.pre,stats.post,stats.combine})
      c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(),main_stream);
    return stats;
  }
  c10::cuda::CUDAGuard guard(x.device());
  const auto m=x.size(0),hc=params_.hc_mult,k=hc*params_.hidden_size,mix=(2+hc)*hc;
  DeepseekHcTriplet result{at::empty({m,hc},fn_.options()),at::empty({m,hc},fn_.options()),at::empty({m,hc,hc},fn_.options())};
  if (!m) return result;
  const auto stream=reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream());
  // The parent's selection (two-batch children); each row's arithmetic
  // follows from slices, block_m and the compensated choice.
  const auto s=parent_rows>0 ? parent_rows : m;
  if (s<m)throw std::invalid_argument("HC parent rows must cover the slice");
  using Backend=DeepseekHcProjectionPolicy::Backend;
  const auto* range=(parts_[0].defined() || tf32_parts_[0].defined()) ? projection_policy_.select(s) : nullptr;
  const bool compensated=range!=nullptr;
  std::int64_t slices=1,block_m=s<=8 ? 8 : (s<=2048 ? 16 : 32);
  if (compensated && range->backend==Backend::deepgemm_tf32) {
    // 16 K splits per TF32 half, 8 when 64-row blocks times 16 splits would
    // exceed the SM count.
    const auto sms=at::cuda::getDeviceProperties(x.get_device())->multiProcessorCount;
    slices=(s+63)/64*16>sms ? 8 : 16; block_m=range->block_m;
  } else if (compensated) { slices=range->slices; block_m=range->block_m; }
  else for (auto n:{80,64,40,32,16,8,4,2,1}) if ((k/64)%n==0) { slices=n; break; }
  at::Tensor partial,sq,residual_partial;
  TritonLaunchArgs a;
  if (compensated && range->backend==Backend::deepgemm_tf32) {
    // Square sums depend only on x, so one result serves both halves.
    auto& gemm=kernels_->deep_gemm();
    const auto x_flat=x.view({m,k});
    auto high=gemm.hc_prenorm(x_flat,tf32_parts_[0],slices);
    auto low=gemm.hc_prenorm(x_flat,tf32_parts_[1],slices);
    partial=std::move(high.dot);sq=std::move(high.square_sum);residual_partial=std::move(low.dot);
  } else if (compensated) {
    partial=at::empty({slices,m,mix},fn_.options());sq=at::empty({slices,m},fn_.options());
    a.pointer(x).pointer(parts_[0]).pointer(parts_[1]).pointer(parts_[2]).pointer(partial).pointer(sq)
        .integer(m).constexpr_int(k).constexpr_int(k/slices).constexpr_int(mix).constexpr_int(pow2(mix))
        .constexpr_int(64).constexpr_int(block_m);
    kernels_->launch_triton("_hc_mix_stats_bf16x3_kernel",a,
        "{'num_warps': 4, 'num_stages': 3, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>((m+block_m-1)/block_m),static_cast<std::uint32_t>(slices),1},stream);
  } else {
    partial=at::empty({slices,m,mix},fn_.options());sq=at::empty({slices,m},fn_.options());
    a.pointer(x).pointer(fn_).pointer(partial).pointer(sq).integer(m).integer(k).integer(k).integer(k)
        .constexpr_int(mix).constexpr_int(std::max<std::int64_t>(16,pow2(mix))).constexpr_int(slices)
        .constexpr_int(block_m).constexpr_int(64).constexpr_string("tf32x3");
    kernels_->launch_triton("_hc_mix_stats_partial_kernel",a,
        "{'num_warps': 4, 'num_stages': 1, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>((m+block_m-1)/block_m),static_cast<std::uint32_t>(slices),1},stream);
  }
  TritonLaunchArgs b;
  if (s==1 || compensated || projection_policy_.plain_fused_sinkhorn) {
    b.pointer(partial).pointer(sq).pointer(scale_).pointer(base_).pointer(result.pre).pointer(result.post).pointer(result.combine)
        .integer(m).float32(1.0/k).float32(params_.rms_norm_eps).constexpr_int(mix).constexpr_int(hc)
        .constexpr_int(slices).constexpr_int(params_.sinkhorn_iters).constexpr_float(params_.hc_eps);
    if (residual_partial.defined()) b.pointer(residual_partial);  // part_mix_residual_ptr
    else b.none();
    kernels_->launch_triton("_hc_mix_reduce_sinkhorn_kernel",b,
        "{'num_warps': 1, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(m),1,1},stream);
  } else {
    auto mixes=at::empty({m,mix},fn_.options());
    b.pointer(partial).pointer(sq).pointer(mixes).integer(m).float32(1.0/k).float32(params_.rms_norm_eps)
        .constexpr_int(mix).constexpr_int(std::max<std::int64_t>(16,pow2(mix))).constexpr_int(slices).constexpr_int(block_m);
    kernels_->launch_triton("_hc_mix_stats_reduce_kernel",b,normal_options,
        {static_cast<std::uint32_t>((m+block_m-1)/block_m),1,1},stream);
    auto split=ops_->hc_split_sinkhorn(mixes,scale_,base_,params_);
    result={std::move(split.layer_input),std::move(split.post),std::move(split.combine)};
  }
  return result;
}
at::Tensor DeepseekV4Hyperconnection::combine(const DeepseekHcState& state,
    std::int64_t parent_rows,const at::Tensor& into) const {
  const auto& x=state.residual; check_residual(x);
  c10::cuda::CUDAGuard guard(x.device());
  const auto m=x.size(0),hc=params_.hc_mult,h=params_.hidden_size;
  if (into.defined() && (into.sizes()!=at::IntArrayRef({m,h}) || !into.is_contiguous() ||
      into.scalar_type()!=x.scalar_type() || into.device()!=x.device()))
    throw std::invalid_argument("HC combine output must be a contiguous [rows, hidden] tensor");
  const auto result=[&](at::Tensor value) {
    if (!into.defined()) return value;
    into.copy_(value);
    return into;
  };
  if (!m) return result(at::empty({0,params_.hidden_size},x.options()));
  if (!state.pre.defined()) return result(qvac_grid::rms_norm(ops_->kernels(), x.select(1,0).contiguous(),norm_,params_.rms_norm_eps));
  const auto& pre=state.pre;
  if (pre.device()!=x.device() || pre.scalar_type()!=at::kFloat || pre.sizes()!=at::IntArrayRef({m,hc}) || pre.stride(1)!=1)
    throw std::invalid_argument("invalid previous HC pre coefficients");
  // The parent's kernel (two-batch children): one program per row.
  const auto s=parent_rows>0 ? parent_rows : m;
  if (s<m)throw std::invalid_argument("HC parent rows must cover the slice");
  const bool prefill=s>=4096 && s<=65536;
  const bool fused=fused_combine_ && (m<=96 || prefill || projection_policy_.fused_combine_all_rows);
  auto out=into.defined() && fused ? into : at::empty({m,h},x.options());
  const auto stream=reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream());
  TritonLaunchArgs a;
  if (fused) {
    a.pointer(x).pointer(pre).pointer(norm_).pointer(out).constexpr_int(x.stride(0)).constexpr_int(pre.stride(0)).constexpr_float(params_.rms_norm_eps);
    if (prefill) kernels_->launch_triton("_hc_combine_norm_prefill",a,normal_options,{static_cast<std::uint32_t>(m),1,1},stream);
    else {
      const auto parts=m<=8 ? 4 : (m<=48 ? 2 : 1);
      a.constexpr_int(parts);
      kernels_->launch_triton("_hc_combine_norm",a,"{'num_warps': 8, 'debug': False, 'instrumentation_mode': ''}",
          {static_cast<std::uint32_t>(m),static_cast<std::uint32_t>(parts),1},stream);
    }
    return out;
  }
  a.pointer(x).pointer(pre).pointer(out).integer(h).integer(x.stride(0)).integer(pre.stride(0))
      .integer(pre.stride(1)).integer(out.stride(0)).constexpr_int(hc).constexpr_int(1024);
  kernels_->launch_triton("_mhc_combine_kernel",a,normal_options,
      {static_cast<std::uint32_t>(m),static_cast<std::uint32_t>((h+1023)/1024),1},stream);
  return result(qvac_grid::rms_norm(ops_->kernels(), out,norm_,params_.rms_norm_eps));
}
DeepseekHcState DeepseekV4Hyperconnection::post(const at::Tensor& output,
    const at::Tensor& residual,const DeepseekHcTriplet& stats,
    std::int64_t parent_rows,const at::Tensor& into) const {
  check_residual(residual);
  c10::cuda::CUDAGuard guard(residual.device());
  const auto m=residual.size(0),h=params_.hidden_size,hc=params_.hc_mult;
  if (output.device()!=residual.device() || output.scalar_type()!=at::kBFloat16 ||
      !output.is_contiguous() || output.sizes()!=at::IntArrayRef({m,h}))
    throw std::invalid_argument("invalid HC branch output");
  for (const auto& t:{stats.pre,stats.post,stats.combine})
    if (t.device()!=residual.device() || t.scalar_type()!=at::kFloat || !t.is_contiguous())
      throw std::invalid_argument("invalid HC coefficient dtype/device/strides");
  if (stats.pre.sizes()!=at::IntArrayRef({m,hc}) || stats.post.sizes()!=stats.pre.sizes() || stats.combine.sizes()!=at::IntArrayRef({m,hc,hc}))
    throw std::invalid_argument("invalid HC coefficient shapes");
  const auto s=parent_rows>0 ? parent_rows : m;
  if (s<m)throw std::invalid_argument("HC parent rows must cover the slice");
  if (into.defined() && (into.sizes()!=residual.sizes() || !into.is_contiguous() ||
      into.scalar_type()!=residual.scalar_type() || into.device()!=residual.device()))
    throw std::invalid_argument("HC post output must be a contiguous tensor shaped like the residual");
  if (!m) return {into.defined() ? into : at::empty_like(residual),stats.pre};
  if (split_post_ && s<=64) {
    auto updated=at::empty_like(residual);
    const auto block=m<=8 ? 128 : 1024;
    TritonLaunchArgs a;
    a.pointer(output).pointer(residual).pointer(stats.post).pointer(stats.combine).pointer(updated).constexpr_int(h).constexpr_int(block);
    kernels_->launch_triton("_mhc_post_split_h_kernel",a,
        "{'num_warps': 4, 'enable_fp_fusion': False, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(m),static_cast<std::uint32_t>((h+block-1)/block),1},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
    if (into.defined()) { into.copy_(updated); return {into,stats.pre}; }
    return {std::move(updated),stats.pre};
  }
  if (into.defined()) {
    ops_->mhc_kernels()->post_into(output,residual,stats.post,stats.combine,params_,mhc_post_num_h_blocks(s,h),into);
    return {into,stats.pre};
  }
  return {ops_->mhc_kernels()->post(output,residual,stats.post,stats.combine,params_,mhc_post_num_h_blocks(m,h)),stats.pre};
}
}  // namespace qvac_grid
