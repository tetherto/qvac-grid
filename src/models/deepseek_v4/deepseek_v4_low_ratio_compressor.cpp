#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_compressor.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
namespace qvac_grid {
DeepseekV41Compressor::DeepseekV41Compressor(const PackageKernels& k,
    at::Tensor wkv,at::Tensor wgate,at::Tensor norm,std::int64_t ratio,double eps,bool fused_gate)
    :kernels_(&k),wkv_(std::move(wkv)),wgate_(std::move(wgate)),norm_(std::move(norm)),ratio_(ratio),eps_(eps) {
  if ((ratio!=1 && ratio!=2) || !std::isfinite(eps) || eps<=0 ||
      wkv_.dim()!=2 || wkv_.size(0)<=0 || wkv_.size(1)<=0 ||
      norm_.sizes()!=at::IntArrayRef({wkv_.size(0)}) ||
      (ratio==2 && (!wgate_.defined() || wgate_.sizes()!=wkv_.sizes())) ||
      (ratio==1 && wgate_.defined()))
    throw std::invalid_argument("invalid ratio-1/2 compressor parameters");
  for (const auto& t:{wkv_,wgate_,norm_}) {
    if (!t.defined()) continue;
    if (!t.is_cuda() || t.get_device()!=k.device_index() || !t.is_contiguous() || t.scalar_type()!=at::kBFloat16)
      throw std::invalid_argument("compressor parameters must be contiguous CUDA BF16");
  }
  if(fused_gate && ratio_==2)wkv_gate_=at::cat({wkv_,wgate_},0);
}
at::Tensor DeepseekV41Compressor::project_fused(const at::Tensor& x) const {
  if(!wkv_gate_.defined() || x.device()!=wkv_gate_.device() || x.dim()!=2 ||
      x.size(1)!=wkv_gate_.size(1) || x.scalar_type()!=at::kBFloat16)
    throw std::invalid_argument("invalid fused low-ratio compressor input");
  return at::mm(x,wkv_gate_.t(),at::kFloat);
}
std::pair<at::Tensor,at::Tensor> DeepseekV41Compressor::project(const at::Tensor& x) const {
  if (x.device()!=wkv_.device() || x.dim()!=2 || x.size(1)!=wkv_.size(1) || x.scalar_type()!=at::kBFloat16)
    throw std::invalid_argument("invalid low-ratio compressor input");
  c10::cuda::CUDAGuard guard(x.device());
  if (ratio_==1) return {at::linear(x,wkv_),{}};
  if(wkv_gate_.defined()) {
    auto fused=project_fused(x);
    return {fused.narrow(1,0,wkv_.size(0)),fused.narrow(1,wkv_.size(0),wkv_.size(0))};
  }
  // torch.mm(..., out_dtype=float32), not conversion before a BF16 GEMM.
  return {at::mm(x,wkv_.t(),at::kFloat),at::mm(x,wgate_.t(),at::kFloat)};
}
at::Tensor DeepseekV41Compressor::finish(const at::Tensor& kv) const {
  if (kv.device()!=norm_.device() || kv.dim()!=2 || kv.size(1)!=norm_.numel() ||
      (kv.scalar_type()!=at::kBFloat16 && kv.scalar_type()!=at::kFloat))
    throw std::invalid_argument("invalid compressor latent");
  c10::cuda::CUDAGuard guard(kv.device());
  auto x=kv.to(at::kBFloat16);
  auto output=at::empty_like(x);
  if (!x.numel()) return output;
  const auto d=x.size(1);
  // Outside the fused kernel's ABI, RMSNorm runs in its generic ATen form.
  if (!x.is_contiguous() || (d!=128 && d!=512)) {
    auto fp=x.to(at::kFloat);
    return (norm_.to(at::kFloat)*(fp*at::rsqrt(fp.square().mean(-1,true)+eps_))).to(at::kBFloat16);
  }
  std::int64_t block=1; while(block<d) block*=2;
  TritonLaunchArgs args;
  args.pointer(x).pointer(norm_).pointer(output).constexpr_int(d).constexpr_float(eps_).constexpr_int(block);
  kernels_->launch_triton("_rmsnorm_fp32_kernel",args,
      "{'num_warps': 4, 'enable_fp_fusion': False, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(x.size(0)),1,1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
  return output;
}
at::Tensor DeepseekV41Compressor::pool_pairs(const at::Tensor& kv,const at::Tensor& score) {
  if (kv.dim()!=3 || kv.size(1)!=2 || score.sizes()!=kv.sizes() || score.device()!=kv.device() ||
      kv.scalar_type()!=at::kFloat || score.scalar_type()!=at::kFloat)
    throw std::invalid_argument("pair pooling requires matching [N,2,D] FP32 tensors");
  return (kv*at::softmax(score,1)).sum(1);
}
}  // namespace qvac_grid
