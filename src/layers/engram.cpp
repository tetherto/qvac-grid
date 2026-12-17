#include "qvac_grid/layers/engram.h"
#include "qvac_grid/kernels/triton_call_abi.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/distributed/symmetric_all_to_all.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <sys/mman.h>
#include <unistd.h>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <vector>
#include <cstdlib>
#include <iostream>

namespace qvac_grid {
namespace {
// Per-rank row counts for an exchange lookup, or nullopt for the global-buffer
// path. `rows` is this shard's MLP-synchronized row count; the exchange spans
// the whole TP group, so DP must cover it (attention TP 1).
std::optional<std::vector<std::int64_t>> dp_exchange_sizes(const DpAttentionRows& dp,
    std::int64_t rows, std::int64_t world) {
  const auto& batch=*dp.batch;
  const auto& topology=dp.config->topology;
  if(!batch.dp_padding_mode || topology.attn_dp_size()!=world)return std::nullopt;
  if(*batch.dp_padding_mode==DpPaddingMode::MAX_LEN) {
    // Every rank holds `rows` padded rows, so the counts survive a capture.
    if(batch.global_dp_buffer_len!=world*rows)return std::nullopt;
    return std::vector<std::int64_t>(world,rows);
  }
  // Graph-only paths branch on the capture mode rather than on the stream's
  // capture status, so the warm-up takes the global-buffer path the capture
  // records and compiles its kernels.
  if(get_is_capture_mode())return std::nullopt;
  const auto& sizes=batch.global_num_tokens_cpu;
  if(!sizes || static_cast<std::int64_t>(sizes->size())!=world ||
     (*sizes)[topology.attn_dp_rank(dp.config->tp_rank)]!=rows)
    return std::nullopt;
  return *sizes;
}
// kernels/ops/embeddings/engram_gather.engram_rows_to_token_major: an
// all-to-all's [world * n, chunk] output (one block per source rank) as
// [n, world * chunk], each token's chunks in source-rank order.
at::Tensor engram_rows_to_token_major(const PackageKernels& kernels,const at::Tensor& received,
    std::int64_t world) {
  if(received.dim()!=2 || !received.is_contiguous() || received.size(0)%world)
    throw std::invalid_argument("Engram all-to-all rows must be contiguous [world * n, chunk]");
  const auto n=received.size(0)/world,chunk=received.size(1);
  auto out=at::empty({n,world*chunk},received.options());
  if(!n || !chunk)return out;
  TritonLaunchArgs args;
  args.pointer(received).pointer(out).integer(n).constexpr_int(world).constexpr_int(chunk)
      .constexpr_int(std::min<std::int64_t>(1024,std::bit_ceil(static_cast<std::uint64_t>(chunk))));
  kernels.launch_triton("_engram_rows_to_token_major_kernel",args,
      "{'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(n*world),1,1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
  return out;
}
}  // namespace
EngramEmbedding::EngramEmbedding(std::int64_t start,std::int64_t rows,std::int64_t dim,
    at::Device device,EngramConfig config,NcclGroup* group,bool mxfp4)
    :start_(start),rows_(rows),dim_(dim),config_(std::move(config)),group_(group) {
  if(start<0 || rows<0 || dim<=0 || dim%32 || (dim&(dim-1)) ||
      rows>std::numeric_limits<std::int64_t>::max()/(dim+dim/32))
    throw std::invalid_argument("invalid Engram FP8 table dimensions");
  if(config_.lookup=="auto")throw std::invalid_argument("Engram config must be resolved before allocation");
  const auto row_bytes = mxfp4 ? dim / 2 : dim;
  const auto dtype = mxfp4 ? at::kByte : at::kFloat8_e4m3fn;
  const auto bytes=std::max<std::int64_t>(1,rows*(row_bytes+dim/32));
  at::Tensor raw;
  if(config_.placement=="cpu") {
    void* ptr=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(ptr==MAP_FAILED)throw std::runtime_error("Engram host table mmap failed");
#ifdef MADV_HUGEPAGE
    madvise(ptr,bytes,MADV_HUGEPAGE);
#endif
    const auto page=sysconf(_SC_PAGESIZE);
    if(page<=0){munmap(ptr,bytes);throw std::runtime_error("Engram host page size unavailable");}
    for(std::int64_t i=0;i<bytes;i+=page)static_cast<unsigned char*>(ptr)[i]=0;
    const auto status=cudaHostRegister(ptr,bytes,cudaHostRegisterDefault);
    if(status!=cudaSuccess){munmap(ptr,bytes);throw std::runtime_error(std::string("Engram cudaHostRegister: ")+cudaGetErrorString(status));}
    raw=at::from_blob(ptr,{bytes},[bytes](void* p){cudaHostUnregister(p);munmap(p,bytes);},
        at::TensorOptions().device(at::kCPU).dtype(at::kByte));
  } else if(config_.lookup=="peer_read" && group && group->world_size()>1) {
    peer_=std::make_unique<PeerDeviceMemory>(bytes,device.index());raw=peer_->bytes();
  } else {
    // Independent caching-allocator parameters outside the peer layout: keep
    // that allocation boundary as well as the dtype.
    weight=at::empty({rows,row_bytes},at::TensorOptions().device(device).dtype(dtype));
    scale=at::empty({rows,dim/32},at::TensorOptions().device(device).dtype(at::kFloat8_e8m0fnu));
    return;
  }
  weight=raw.narrow(0,0,rows*row_bytes).view(dtype).view({rows,row_bytes});
  scale=raw.narrow(0,rows*row_bytes,rows*(dim/32)).view(at::kFloat8_e8m0fnu).view({rows,dim/32});
  if(std::getenv("QVAC_GRID_MEMORY_PROFILE_TRACE"))
    std::cerr<<"Engram storage: device="<<weight.device()<<" placement="<<config_.placement
        <<" lookup="<<config_.lookup<<" row_start="<<start_<<" rows="<<rows_<<" dim="<<dim_
        <<" weight_bytes="<<weight.nbytes()<<" scale_bytes="<<scale.nbytes()
        <<" vmm_bytes="<<(peer_?peer_->allocated_bytes():0)<<'\n';
}
void EngramEmbedding::use_symmetric_exchange(std::shared_ptr<SymmetricAllToAll>& exchange,
    std::int64_t max_local_rows,std::int64_t columns) {
  if(config_.lookup!="all_to_all" || peer_ || !group_ || !symmetric_peer_copies_available(*group_))
    return;
  const auto world=group_->world_size();
  if(max_local_rows<0 || columns<=0 || columns%world)
    throw std::invalid_argument("Engram symmetric exchange needs whole hash columns per TP rank");
  if(!exchange)exchange=std::make_shared<SymmetricAllToAll>(*group_);
  // The exchanged rows are owned_rows' BF16 [tokens, columns / world * dim].
  exchange->reserve(world*max_local_rows*(columns/world)*dim_*
                    static_cast<std::int64_t>(c10::elementSize(at::kBFloat16)));
  exchange_=exchange;
}
void EngramEmbedding::finish_load() {
  if(!peer_ || starts_.defined())return;
  c10::cuda::CUDAGuard guard(weight.device());
  c10::cuda::getCurrentCUDAStream().synchronize();
  const auto bases=peer_->connect(*group_);
  const std::int64_t meta[]{start_,rows_};
  std::vector<std::uint8_t> bytes(sizeof(meta));std::memcpy(bytes.data(),meta,sizeof(meta));
  const auto gathered=group_->all_gather_bytes(bytes);
  const auto padded=std::bit_ceil(bases.size());
  std::vector<std::int64_t> starts(padded,std::numeric_limits<std::int64_t>::max()),w(padded),s(padded);
  for(std::size_t i=0;i<bases.size();++i) {
    std::int64_t m[2];
    if(gathered[i].size()!=sizeof(m))throw std::runtime_error("invalid Engram shard metadata");
    std::memcpy(m,gathered[i].data(),sizeof(m));
    if(m[0]<0 || m[1]<0 || (i==0 ? m[0]!=0 : m[0]<starts[i-1]))
      throw std::runtime_error("Engram peer shards must have ordered starts beginning at zero");
    starts[i]=m[0];w[i]=bases[i]-m[0]*weight.size(1);s[i]=bases[i]+m[1]*weight.size(1)-m[0]*(dim_/32);
  }
  const auto upload=[&](const auto& v){return at::tensor(v,at::TensorOptions().dtype(at::kLong)).to(weight.device());};
  starts_=upload(starts);w_bias_=upload(w);s_bias_=upload(s);
  c10::cuda::getCurrentCUDAStream().synchronize();group_->barrier();
}
at::Tensor EngramEmbedding::forward(const PackageKernels& kernels,const at::Tensor& input,
    const std::function<void(at::Tensor&)>& all_reduce,const DpAttentionRows* dp) const {
  if(!input.is_cuda() || input.dim()!=2 ||
      (input.scalar_type()!=at::kLong && input.scalar_type()!=at::kInt))
    throw std::invalid_argument("Engram IDs must be CUDA int32/int64 [tokens, columns]");
  c10::cuda::CUDAGuard guard(input.device());
  auto ids=input.contiguous();
  if(peer_) {
    auto out=at::empty({ids.size(0),ids.size(1),dim_},ids.options().dtype(at::kBFloat16));
    if(!ids.numel())return out;
    if(!starts_.defined())throw std::logic_error("Engram peer shards require finish_load");
    TritonLaunchArgs args;
    args.pointer(ids).integer(ids.stride(0)).pointer(out).pointer(w_bias_).pointer(s_bias_).pointer(starts_)
        .integer(ids.size(1)).constexpr_int(dim_).constexpr_int(32).constexpr_int(8)
        .constexpr_int(std::bit_width(static_cast<std::uint64_t>(starts_.numel()))-1)
        .constexpr_float(std::ldexp(1.0,-127));
    require_triton_call_abi(kernels,"_engram_gather_peer_kernel","mxfp4_v1");
    args.constexpr_bool(weight.scalar_type() == at::kByte);
    kernels.launch_triton("_engram_gather_peer_kernel",args,
        "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(ids.size(0)),static_cast<std::uint32_t>((ids.size(1)+7)/8),1},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
    return out;
  }
  const bool sharded=group_ && group_->world_size()>1;
  if(dp && sharded) {
    if(!dp->batch || !dp->config || !dp->tp || !dp->attn_tp || !dp->batch->dp_padding_mode)
      throw std::logic_error("Engram DP lookup requires an MLP-synchronized batch");
    auto& batch=*dp->batch;
    const auto real=ids.size(0),local=dp->local_rows,columns=ids.size(1);
    if(real>local)throw std::invalid_argument("Engram DP ids exceed the MLP-synchronized rows");
    // DP-sharded lookup exchanges: gather every rank's ids over TP, look up
    // owned rows (reduce_scatter) or this rank's hash columns (all_to_all), and
    // hand each rank its own tokens.
    if(config_.lookup=="reduce_scatter" || config_.lookup=="all_to_all") {
      const auto world=group_->world_size();
      if(auto sizes=dp_exchange_sizes(*dp,local,world)) {
        const auto total=std::accumulate(sizes->begin(),sizes->end(),std::int64_t{0});
        if(total==0)return at::empty({real,columns,dim_},ids.options().dtype(at::kBFloat16));
        auto source=real==local ? ids : at::constant_pad_nd(ids,{0,0,0,local-real});
        auto gathered=at::empty({total,columns},ids.options());
        group_->all_gatherv(gathered,source,*sizes);
        at::Tensor out;
        if(config_.lookup=="reduce_scatter") {
          auto values=owned_rows(kernels,gathered).view({total,columns*dim_});
          out=at::empty({local,columns*dim_},values.options());
          group_->reduce_scatterv(out,values,*sizes);
        } else {
          if(columns%world)throw std::logic_error("Engram all_to_all requires whole hash columns per TP rank");
          const auto k=columns/world;
          // Hash ids are [token, n-gram size, head]: this rank's columns.
          auto own=gathered.narrow(1,group_->rank()*k,k).contiguous();
          auto values=owned_rows(kernels,own).view({total,k*dim_});
          at::Tensor received;
          if(exchange_)received=exchange_->exchange(values,*sizes);
          else {
            received=at::empty({world*local,k*dim_},values.options());
            const std::vector<std::int64_t> output_splits(world,local);
            group_->all_to_all_single(received,values,output_splits,*sizes);
          }
          out=engram_rows_to_token_major(kernels,received,world);
        }
        return out.narrow(0,0,real).view({real,columns,dim_});
      }
    }
    // The MAX_LEN gather may zero its local input in place, hence the copy.
    auto source=real==local ? ids.clone() : at::constant_pad_nd(ids,{0,0,0,local-real});
    const auto rows=batch.global_dp_buffer_len;
    auto global=at::empty({rows,columns},ids.options());
    dp_gather_replicate(global,source,batch,*dp->config,*dp->tp,*dp->attn_tp,dp->kernels);
    if(rows==0)return at::empty({real,columns,dim_},ids.options().dtype(at::kBFloat16));
    auto values=owned_rows(kernels,global).view({rows,columns*dim_});
    auto out=at::empty({local,columns*dim_},values.options());
    const auto& topology=dp->config->topology;
    if(*batch.dp_padding_mode==DpPaddingMode::MAX_LEN &&
       group_->world_size()==topology.attn_dp_size() && rows==group_->world_size()*local) {
      dp_reduce_scatter_tensor(out,values,*dp->config,*dp->tp,*dp->attn_tp);
    } else {
      all_reduce(values);
      dp_scatter(out,values,batch,*dp->config,dp->kernels);
    }
    return out.narrow(0,0,real).view({real,columns,dim_});
  }
  auto out=owned_rows(kernels,ids);
  if(ids.numel() && sharded)all_reduce(out);
  return out;
}
at::Tensor EngramEmbedding::owned_rows(const PackageKernels& kernels,const at::Tensor& ids) const {
  auto out=at::empty({ids.size(0),ids.size(1),dim_},ids.options().dtype(at::kBFloat16));
  if(!ids.numel())return out;
  TritonLaunchArgs args;
  auto flat=ids.reshape({-1}),destinations=flat;
  const bool sort=config_.placement=="cpu";
  if(sort)std::tie(flat,destinations)=at::sort(flat);
  require_triton_call_abi(kernels,"_engram_gather_kernel","rows_mxfp4_v1");
  args.integer(reinterpret_cast<std::int64_t>(weight.data_ptr())).integer(reinterpret_cast<std::int64_t>(scale.data_ptr()))
      .pointer(flat).pointer(destinations).pointer(out).integer(start_).integer(start_+rows_)
      .integer(ids.numel()).constexpr_int(dim_).constexpr_int(32).constexpr_int(1)
      .constexpr_float(std::ldexp(1.0,-127)).constexpr_bool(sort).constexpr_bool(weight.scalar_type() == at::kByte);
  kernels.launch_triton("_engram_gather_kernel",args,
      "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(ids.numel()),1,1},reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
  return out;
}
} // namespace qvac_grid
