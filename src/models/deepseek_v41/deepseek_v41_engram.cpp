#include "qvac_grid/models/deepseek_v41/deepseek_v41_engram.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/kernels/triton_call_abi.h"
#include <limits>

namespace qvac_grid {
at::Tensor deepseek_v41_engram_gather(
    const PackageKernels& kernels, const at::Tensor& weight,
    const at::Tensor& scales, const at::Tensor& input_ids,
    std::int64_t row_start, bool sort_ids) {
  if (!input_ids.is_cuda() || !input_ids.is_contiguous() ||
      (input_ids.scalar_type()!=at::kLong && input_ids.scalar_type()!=at::kInt) ||
      weight.dim()!=2 || scales.dim()!=2 || weight.scalar_type()!=at::kFloat8_e4m3fn ||
      scales.scalar_type()!=at::kFloat8_e8m0fnu || !weight.is_contiguous() || !scales.is_contiguous() ||
      weight.size(0)!=scales.size(0) || weight.size(1)!=scales.size(1)*32 ||
      weight.size(1)<=0 || (weight.size(1)&(weight.size(1)-1)) || row_start<0 ||
      input_ids.numel()>std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("invalid V4.1 Engram gather tensors");
  c10::cuda::CUDAGuard guard(input_ids.device());
  for (const auto& table : {weight,scales}) {
    if (table.is_cuda()) {
      if (table.device()!=input_ids.device())
        throw std::invalid_argument("Engram table belongs to a different CUDA device");
    } else {
      cudaPointerAttributes attrs{};
      if (cudaPointerGetAttributes(&attrs,table.data_ptr())!=cudaSuccess || attrs.type!=cudaMemoryTypeHost)
        throw std::invalid_argument("Engram host table must be CUDA registered");
    }
  }
  auto ids=input_ids.reshape({-1});
  auto output=at::empty({ids.numel(),weight.size(1)},ids.options().dtype(at::kBFloat16));
  if (!ids.numel()) return output;
  at::Tensor destinations=ids;
  if (sort_ids) std::tie(ids,destinations)=at::sort(ids);
  require_triton_call_abi(kernels,"_engram_gather_kernel","rows_mxfp4_v1");
  TritonLaunchArgs args;
  args.integer(reinterpret_cast<std::int64_t>(weight.data_ptr()))
      .integer(reinterpret_cast<std::int64_t>(scales.data_ptr()))
      .pointer(ids).pointer(destinations).pointer(output)
      .integer(row_start).integer(row_start+weight.size(0)).integer(ids.numel())
      .constexpr_int(weight.size(1)).constexpr_int(32)
      // _gather_rows_per_program: one row per program except on SM103/SM107.
      .constexpr_int(1)
      .constexpr_float(std::ldexp(1.0,-127)).constexpr_bool(sort_ids).constexpr_bool(false);
  kernels.launch_triton("_engram_gather_kernel",args,
      "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(ids.numel()),1,1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
  return output;
}

at::Tensor deepseek_v41_engram_gate(
    const PackageKernels& kernels, const at::Tensor& residual,
    const at::Tensor& kv, const at::Tensor& q_weight, const at::Tensor& k_weight,
    double eps, double clamp_value, const at::Tensor& input_ids,
    std::optional<std::int64_t> image_token_id) {
  if (!residual.is_cuda() || residual.dim()!=3 || kv.dim()!=2 ||
      residual.size(1)<=0 || residual.size(2)<=0 || !std::isfinite(eps) || eps<0 ||
      !std::isfinite(clamp_value) || clamp_value<0)
    throw std::invalid_argument("invalid V4.1 Engram gate input");
  const auto t=residual.size(0), hc=residual.size(1), dim=residual.size(2);
  if (kv.sizes()!=at::IntArrayRef({t,(hc+1)*dim}) ||
      q_weight.sizes()!=at::IntArrayRef({hc,dim}) || k_weight.sizes()!=q_weight.sizes() ||
      t>std::numeric_limits<std::uint32_t>::max()/hc)
    throw std::invalid_argument("invalid V4.1 Engram gate dimensions");
  for (const auto& tensor : {residual,kv,q_weight,k_weight})
    if (tensor.device()!=residual.device() || !tensor.is_contiguous() ||
        (tensor.scalar_type()!=at::kBFloat16 && tensor.scalar_type()!=at::kFloat))
      throw std::invalid_argument("invalid V4.1 Engram gate dtype/device/strides");
  if(input_ids.defined() && (!image_token_id || !input_ids.is_contiguous() ||
      input_ids.device()!=residual.device() || input_ids.sizes()!=at::IntArrayRef({t}) ||
      (input_ids.scalar_type()!=at::kInt && input_ids.scalar_type()!=at::kLong)))
    throw std::invalid_argument("invalid V4.1 Engram image mask");
  c10::cuda::CUDAGuard guard(residual.device());
  auto out=at::empty_like(residual);
  if (!t) return out;
  std::int64_t block=1;
  while (block<dim) block*=2;
  TritonLaunchArgs args;
  args.pointer(residual).pointer(kv).pointer(q_weight).pointer(k_weight);
  if(input_ids.defined())args.pointer(input_ids);else args.none();
  args.pointer(out);
  if(input_ids.defined())args.integer(*image_token_id);else args.none();
  args.constexpr_int(dim).constexpr_int(hc)
      .constexpr_float(eps).constexpr_float(clamp_value).constexpr_int(block).constexpr_bool(input_ids.defined());
  kernels.launch_triton("_engram_gate_kernel",args,
      "{'num_warps': 4, 'enable_fp_fusion': False, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(t*hc),1,1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
  return out;
}
}  // namespace qvac_grid

namespace qvac_grid {
DeepseekV41EngramHistory::DeepseekV41EngramHistory(
    const PackageKernels& kernels, at::Tensor token_map, at::Tensor multipliers,
    at::Tensor primes, at::Tensor offsets, std::int64_t pad_id, std::int64_t slots)
    : kernels_(&kernels), token_map_(std::move(token_map)),
      multipliers_(std::move(multipliers)), primes_(std::move(primes)),
      offsets_(std::move(offsets)), pad_id_(pad_id), slots_(slots) {
  if (!token_map_.is_cuda() || token_map_.dim()!=1 || multipliers_.dim()!=2 ||
      primes_.dim()!=3 || offsets_.dim()!=2 || slots<=0 || pad_id<0)
    throw std::invalid_argument("invalid Engram hash metadata");
  const auto layers=multipliers_.size(0), n=multipliers_.size(1), heads=primes_.size(2);
  if (layers<=0 || n<2 || (n&(n-1)) || heads<=0 || (heads&(heads-1)) ||
      primes_.sizes()!=at::IntArrayRef({layers,n-1,heads}) ||
      offsets_.sizes()!=at::IntArrayRef({layers,(n-1)*heads}))
    throw std::invalid_argument("invalid Engram hash parameter dimensions");
  for (const auto& tensor : {token_map_,multipliers_,primes_,offsets_})
    if (tensor.device()!=token_map_.device() || tensor.scalar_type()!=at::kLong || !tensor.is_contiguous())
      throw std::invalid_argument("Engram hash parameters must be contiguous device int64");
  history_=at::zeros({slots+1,n-1},token_map_.options().dtype(at::kInt));
}
void DeepseekV41EngramHistory::restore(std::int64_t slot,const std::vector<std::int64_t>& prefix) {
  if (slot<0 || slot>=slots_) throw std::out_of_range("Engram request slot");
  auto destination=history_[slot];
  if (prefix.empty()) {
    destination.zero_();
    return;
  }
  const auto count=history_.size(1);
  std::vector<std::int32_t> row(count,0);
  for (std::int64_t i=0;i<std::min<std::int64_t>(count,prefix.size());++i) {
    const auto id=prefix[prefix.size()-1-i];
    if (id<0 || id>=token_map_.size(0)) throw std::invalid_argument("Engram token id outside tokenizer vocabulary");
    row[count-1-i]=static_cast<std::int32_t>(id);
  }
  copy_host_values(destination,row,at::kInt);
}
void DeepseekV41EngramHistory::release(std::int64_t slot) { restore(slot,{}); }
std::pair<at::Tensor,at::Tensor> DeepseekV41EngramHistory::hash(
    const at::Tensor& ids,const at::Tensor& positions,const at::Tensor& slots,
    const at::Tensor& starts,const at::Tensor& out_cache_loc,
    std::int64_t num_real,bool is_extend,const at::Tensor& predecessors) {
  const auto total=ids.numel(), n=multipliers_.size(1), layers=multipliers_.size(0),heads=primes_.size(2);
  for (const auto& t : {ids,positions,slots,out_cache_loc})
    if (t.device()!=history_.device() || t.dim()!=1 || !t.is_contiguous() ||
        (t.scalar_type()!=at::kLong && t.scalar_type()!=at::kInt))
      throw std::invalid_argument("invalid Engram batch metadata");
  if (positions.numel()!=total || out_cache_loc.numel()!=total || num_real<0 || num_real>total ||
      (!is_extend && slots.numel()!=total) || (is_extend && (!starts.defined() ||
       starts.device()!=history_.device() || starts.dim()!=1 || !starts.is_contiguous() ||
       starts.numel()!=slots.numel() || (starts.scalar_type()!=at::kLong && starts.scalar_type()!=at::kInt))))
    throw std::invalid_argument("inconsistent Engram batch metadata");
  if (predecessors.defined() && (!is_extend || predecessors.device()!=history_.device() ||
      predecessors.scalar_type()!=at::kInt || !predecessors.is_contiguous() ||
      predecessors.sizes()!=at::IntArrayRef({slots.numel(),n-1})))
    throw std::invalid_argument("invalid Engram extend predecessors");
  c10::cuda::CUDAGuard guard(ids.device());
  auto out=at::empty({total,layers,(n-1)*heads},history_.options().dtype(at::kLong));
  auto tokens=is_extend ? at::empty({total,n},history_.options()) : out;
  if (!total) return {out,tokens};
  const auto bs=is_extend ? slots.numel() : 0;
  std::int64_t bits=0;
  for (auto value=bs;value;value>>=1) ++bits;
  TritonLaunchArgs args;
  args.pointer(ids).pointer(positions).pointer(out).pointer(is_extend ? starts : out)
      .pointer(slots).pointer(predecessors.defined()?predecessors:history_).pointer(token_map_).pointer(multipliers_)
      .pointer(primes_).pointer(offsets_).pointer(is_extend ? out : out_cache_loc)
      .pointer(tokens).pointer(out).integer(total).integer(num_real).integer(bs)
      .integer(bits).integer(pad_id_).integer(-1).integer(0)
      .constexpr_int(is_extend ? 2 : 0).constexpr_int(1).constexpr_bool(!predecessors.defined())
      .constexpr_bool(false).constexpr_bool(!is_extend).constexpr_bool(is_extend)
      .constexpr_int(n).constexpr_int(layers).constexpr_int(heads).constexpr_int(32)
      .constexpr_bool(is_extend);
  kernels_->launch_triton("_engram_hash_kernel",args,
      "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>((total+31)/32),1,1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
  return {out,tokens};
}
at::Tensor DeepseekV41EngramHistory::decode(const at::Tensor& ids,const at::Tensor& positions,
    const at::Tensor& slots,const at::Tensor& locations) {
  return hash(ids,positions,slots,{},locations,ids.numel(),false).first;
}
DeepseekV41EngramHistory::VerifyHistory DeepseekV41EngramHistory::verify(
    const at::Tensor& ids,const at::Tensor& positions,const at::Tensor& slots,
    const at::Tensor& starts,const at::Tensor& locations) {
  auto [hashes,tokens]=hash(ids,positions,slots,starts,locations,ids.numel(),true);
  return {hashes,tokens,slots,starts,locations};
}
void DeepseekV41EngramHistory::commit_verified(const VerifyHistory& v,const at::Tensor& lengths) {
  if(lengths.device()!=history_.device() || lengths.dim()!=1 || lengths.numel()!=v.slots.numel() ||
     (lengths.scalar_type()!=at::kInt && lengths.scalar_type()!=at::kLong) || !lengths.is_contiguous())
    throw std::invalid_argument("invalid DSpark Engram commit lengths");
  if(!v.slots.numel())return;
  TritonLaunchArgs args;
  args.pointer(history_).pointer(v.tokens).pointer(v.slots).pointer(v.starts).pointer(lengths)
      .pointer(v.locations).integer(v.tokens.size(0)).constexpr_int(multipliers_.size(1)).constexpr_bool(true);
  kernels_->launch_triton("_engram_commit_extend_history_kernel",args,
      "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(v.slots.numel()),1,1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
}
at::Tensor DeepseekV41EngramHistory::extend(const at::Tensor& ids,const at::Tensor& positions,
    const at::Tensor& slots,const at::Tensor& starts,const at::Tensor& lengths,
    const at::Tensor& locations,std::int64_t num_real,const at::Tensor& predecessors) {
  if (lengths.device()!=history_.device() || lengths.dim()!=1 || !lengths.is_contiguous() ||
      lengths.numel()!=slots.numel() || (lengths.scalar_type()!=at::kLong && lengths.scalar_type()!=at::kInt))
    throw std::invalid_argument("invalid Engram extend lengths");
  auto [out,tokens]=hash(ids,positions,slots,starts,locations,num_real,true,predecessors);
  if (ids.numel() && slots.numel()) {
    c10::cuda::CUDAGuard guard(ids.device());
    TritonLaunchArgs args;
    args.pointer(history_).pointer(tokens).pointer(slots).pointer(starts).pointer(lengths)
        .pointer(locations).integer(ids.numel()).constexpr_int(multipliers_.size(1)).constexpr_bool(true);
    kernels_->launch_triton("_engram_commit_extend_history_kernel",args,
        "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(slots.numel()),1,1},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
  }
  return out;
}
}  // namespace qvac_grid
