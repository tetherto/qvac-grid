#include "qvac_grid/models/deepseek_v41/deepseek_v41_paged_indexer.h"
#include "qvac_grid/kernels/tvm_ffi_bridge.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <tvm/ffi/function.h>
#include <algorithm>
namespace qvac_grid {
namespace {
void vector_on(const at::Tensor& x,const at::Tensor& ref,at::ScalarType type,std::int64_t rows) {
  if(x.device()!=ref.device() || x.scalar_type()!=type || x.dim()!=1 || x.numel()!=rows || !x.is_contiguous())
    throw std::invalid_argument("invalid V4.1 paged indexer vector");
}
void table_on(const at::Tensor& x,const at::Tensor& ref) {
  if(x.device()!=ref.device() || x.scalar_type()!=at::kInt || x.dim()!=2 || x.stride(1)!=1)
    throw std::invalid_argument("invalid V4.1 request-to-token table");
}
constexpr auto launch_options="{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}";
}
DeepseekV41PagedIndexer::DeepseekV41PagedIndexer(const PackageKernels& k,DeepseekAotOps& ops):kernels_(&k),ops_(&ops) {
  cudaDeviceProp prop{};
  if(cudaGetDeviceProperties(&prop,k.device_index())!=cudaSuccess)
    throw std::runtime_error("cannot query V4.1 indexer SM count");
  num_sms_=prop.multiProcessorCount;
}
at::Tensor DeepseekV41PagedIndexer::scores(const at::Tensor& query,const at::Tensor& weight,
    const at::Tensor& req,const at::Tensor& request_table,const at::Tensor& lens,
    const at::Tensor& cache,std::int64_t page,std::int64_t width,std::int64_t ratio,
    const at::Tensor& mask) const {
  if(!query.is_cuda() || query.get_device()!=kernels_->device_index() ||
     query.scalar_type()!=at::kBFloat16 || query.dim()!=3 || query.size(2)!=128 || query.size(1)<=0 ||
     weight.device()!=query.device() || weight.dim()!=2 || weight.size(0)!=query.size(0) || weight.size(1)!=query.size(1) ||
     cache.device()!=query.device() || cache.scalar_type()!=at::kByte || cache.dim()!=2 || cache.stride(1)!=1 ||
     page<=0 || cache.size(1)!=page*68 || (ratio!=1 && ratio!=2) || width<0)
    throw std::invalid_argument("invalid V4.1 paged FP4 score inputs");
  vector_on(req,query,at::kLong,query.size(0)); vector_on(lens,query,at::kInt,query.size(0)); table_on(request_table,query);
  if(width>request_table.size(1)/ratio || (mask.defined() &&
      (mask.device()!=query.device() || mask.scalar_type()!=at::kBool || mask.dim()!=2 ||
       mask.size(0)!=query.size(0) || mask.size(1)<width || mask.stride(1)!=1)))
    throw std::invalid_argument("invalid V4.1 score capacity/mask");
  c10::cuda::CUDAGuard guard(query.device());
  auto q=query.contiguous(),w=weight.to(at::kBFloat16).contiguous();
  auto out=at::empty({q.size(0),(width+31)/32*32},q.options().dtype(at::kFloat)).narrow(1,0,width);
  if(!q.size(0) || !width) return out;
  TritonLaunchArgs a;
  a.pointer(q).pointer(w).pointer(req).pointer(request_table).pointer(lens).pointer(cache);
  if(mask.defined()) a.pointer(mask); else a.none();
  a.pointer(out).integer(width).integer(page).integer(cache.stride(0)).integer(request_table.stride(0))
   .integer(mask.defined()?mask.stride(0):0).integer(out.stride(0)).integer(q.stride(0)).integer(q.stride(1)).integer(w.stride(0))
   .constexpr_int(q.size(1)).constexpr_int(64).constexpr_int(ratio).constexpr_bool(mask.defined()).constexpr_int(64);
  const auto workers=std::min((width+63)/64,(num_sms_*4+q.size(0)-1)/q.size(0));
  kernels_->launch_triton("_fp4_index_logits_paged_kernel",a,launch_options,
      {static_cast<std::uint32_t>(q.size(0)),static_cast<std::uint32_t>(workers),1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
  return out;
}
at::Tensor DeepseekV41PagedIndexer::upcast_scores(const at::Tensor& logits,
    const at::Tensor& lengths, const at::Tensor& keep) const {
  if (!logits.is_cuda() || logits.get_device() != kernels_->device_index() ||
      logits.dim() != 2 || logits.scalar_type() != at::kBFloat16 ||
      logits.stride(1) != 1 || logits.stride(0) < logits.size(1))
    throw std::invalid_argument("invalid paged BF16 index scores");
  const auto rows = logits.size(0), width = logits.size(1);
  vector_on(lengths, logits, at::kInt, rows);
  if (keep.defined() && (keep.device() != logits.device() || keep.scalar_type() != at::kBool ||
      keep.dim() != 2 || keep.size(0) != rows || keep.size(1) < width || keep.stride(1) != 1))
    throw std::invalid_argument("invalid paged index candidate mask");
  c10::cuda::CUDAGuard guard(logits.device());
  auto out = at::empty_strided(logits.sizes(), logits.strides(), logits.options().dtype(at::kFloat));
  if (!rows || !width) return out;
  constexpr std::int64_t block = 1024;
  const auto splits = std::min((width + block - 1) / block, std::max<std::int64_t>(1, 1024 / rows));
  TritonLaunchArgs args;
  args.pointer(logits).pointer(out).pointer(lengths).integer(logits.stride(0));
  if (keep.defined()) args.pointer(keep); else args.none();
  args.integer(keep.defined() ? keep.stride(0) : 0).constexpr_bool(keep.defined()).constexpr_int(block);
  kernels_->launch_triton(
      "qvac_grid_triton_kernels.qvac_grid.paged_index_logits._upcast_paged_index_logits", args, launch_options,
      {static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(splits), 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
  return out;
}
at::Tensor DeepseekV41PagedIndexer::plan(const at::Tensor& lengths) const {
  auto meta=at::empty({lengths.numel()+1,2},lengths.options());
  ops_->plan_topk_v2(lengths,meta); return meta;
}
at::Tensor DeepseekV41PagedIndexer::publish_blocks(const at::Tensor& scores,const at::Tensor& lengths,std::int64_t topk) const {
  if(!scores.is_cuda() || scores.get_device()!=kernels_->device_index() || scores.dim()!=2 || scores.scalar_type()!=at::kFloat || scores.stride(1)!=1 || scores.stride(0)%8 || topk<=0)
    throw std::invalid_argument("invalid V4.1 block-max inputs");
  vector_on(lengths,scores,at::kInt,scores.size(0));
  auto nblocks=at::floor_divide(lengths+7,8),meta=plan(nblocks);
  auto keys=at::empty({scores.size(0),(scores.size(1)+31)/32*4},scores.options());
  tvm_bridge::DlView sv(scores),lv(lengths),kv(keys);
  tvm_bridge::StreamScope stream(scores.device());
  tvm::ffi::Function::InvokeExternC(nullptr,kernels_->tvm_function("block_amax_fp32","amax8_varlen"),
      sv.view(),lv.view(),kv.view(),std::int64_t{0});
  return ops_->topk_raw_v2(keys,nblocks,meta,topk);
}
at::Tensor DeepseekV41PagedIndexer::block_mask(const at::Tensor& blocks,std::int64_t width) {
  if(blocks.dim()!=2 || blocks.scalar_type()!=at::kInt || width<0)
    throw std::invalid_argument("invalid V4.1 candidate blocks");
  const auto n=(width+7)/8;
  auto keep=at::zeros({blocks.size(0),n+1},blocks.options().dtype(at::kBool));
  keep.scatter_(1,blocks.to(at::kLong).masked_fill(blocks<0,n),true);
  return at::repeat_interleave(keep.narrow(1,0,n),8,1).narrow(1,0,width);
}
void DeepseekV41PagedIndexer::finish(const at::Tensor& idx,const at::Tensor& scores,
    const at::Tensor& lens,const at::Tensor& req,const at::Tensor& table,
    at::Tensor pages,at::Tensor raw,std::int64_t ratio,bool mask) const {
  if(!scores.is_cuda() || scores.get_device()!=kernels_->device_index() || scores.dim()!=2 || scores.scalar_type()!=at::kFloat || scores.stride(1)!=1 ||
     idx.device()!=scores.device() || idx.dim()!=2 || idx.scalar_type()!=at::kInt || idx.size(0)!=scores.size(0) || idx.stride(1)!=1 ||
     pages.device()!=scores.device() || pages.dim()!=2 || pages.scalar_type()!=at::kInt || pages.size(0)<scores.size(0) || pages.stride(1)!=1 ||
     (ratio!=1 && ratio!=2) ||
     (raw.defined() && (raw.device()!=pages.device() || raw.scalar_type()!=at::kInt || raw.sizes()!=pages.sizes() || raw.stride(1)!=1)))
    throw std::invalid_argument("invalid V4.1 top-k writeback buffers");
  vector_on(lens,scores,at::kInt,scores.size(0));vector_on(req,scores,at::kLong,scores.size(0));table_on(table,scores);
  if(scores.size(1)>table.size(1)/ratio) throw std::invalid_argument("V4.1 top-k capacity exceeds request table");
  if(!pages.size(0)) return;
  c10::cuda::CUDAGuard guard(scores.device());
  TritonLaunchArgs a;
  a.pointer(idx).pointer(scores).pointer(lens).pointer(req).pointer(table).pointer(pages);
  if(raw.defined()) a.pointer(raw); else a.none();
  std::int64_t block=1;while(block<std::max(pages.size(1),idx.size(1)))block*=2;
  a.constexpr_int(lens.numel()).constexpr_int(idx.size(1)).constexpr_int(scores.size(1)).constexpr_int(pages.size(1))
   .constexpr_int(idx.stride(0)).constexpr_int(scores.stride(0)).constexpr_int(table.stride(0)).constexpr_int(pages.stride(0))
   .constexpr_int(raw.defined()?raw.stride(0):0).constexpr_int(ratio).constexpr_bool(mask).constexpr_bool(raw.defined()).constexpr_int(block);
  kernels_->launch_triton("_finish_paged_indexer_topk_kernel",a,launch_options,
      {static_cast<std::uint32_t>(pages.size(0)),1,1},reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
}
at::Tensor DeepseekV41PagedIndexer::select(const at::Tensor& scores,const at::Tensor& lengths,
    const at::Tensor& requests,const at::Tensor& table,const at::Tensor& meta,
    std::int64_t ratio,std::int64_t topk,bool masked,at::Tensor raw) const {
  if(topk<=0 || scores.dim()!=2 || scores.size(1)<=0) throw std::invalid_argument("invalid V4.1 top-k width");
  auto idx=ops_->topk_raw_v2(scores,lengths,meta,std::min(topk,scores.size(1)));
  auto out=at::empty({scores.size(0),topk},lengths.options());
  finish(idx,scores,lengths,requests,table,out,raw,ratio,masked); return out;
}
}  // namespace qvac_grid
