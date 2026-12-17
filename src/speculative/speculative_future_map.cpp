#include "qvac_grid/speculative/speculative_future_map.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {
c10::cuda::CUDAStream copy_stream_for(const at::Device& device,std::int64_t slots,
                                     std::int64_t rows,std::int64_t width) {
  if(!device.is_cuda() || slots<2 || rows<1 || rows>=slots || width<1)
    throw std::invalid_argument("invalid speculative future-map geometry");
  return c10::cuda::getStreamFromPool(false,device.index());
}
void record(const at::Tensor& x,c10::cuda::CUDAStream stream) {
  if(x.defined())c10::cuda::CUDACachingAllocator::recordStream(x.storage().data_ptr(),stream);
}
}
SpeculativeFutureMap::SpeculativeFutureMap(const at::Device& device,
    std::int64_t slots,std::int64_t rows,std::int64_t width)
    :device_(device),state_slots_(slots),max_rows_(rows),width_(width),
     copy_stream_(copy_stream_for(device,slots,rows,width)) {
  c10::cuda::CUDAGuard guard(device_);
  auto options=at::TensorOptions().device(device_).dtype(at::kLong);
  seq_lens_=at::zeros({slots},options);bonus_tokens_=at::zeros({slots},options);
  for(auto& b:buffers_)b.host_values=at::empty({rows,1+width},
      options.device(at::kCPU).pinned_memory(is_pin_memory_available(device_)));
  if(is_confidential_compute())async_d2h_=std::make_unique<AsyncD2HCopyWorker>(device_);
}
SpeculativeFutureMap::~SpeculativeFutureMap() {
  try {copy_stream_.synchronize();} catch(...) {}
  try {if(prepare_copy_stream_)prepare_copy_stream_->synchronize();} catch(...) {}
}
void SpeculativeFutureMap::validate_slots(const at::Tensor& slots) const {
  if(slots.device()!=device_ || slots.scalar_type()!=at::kLong || slots.dim()!=1 ||
     slots.numel()<1 || slots.numel()>max_rows_ || !slots.is_contiguous())
    throw std::invalid_argument("invalid speculative future-map rows");
}
void SpeculativeFutureMap::seed(std::int64_t slot,std::int64_t length,const at::Tensor& bonus) {
  if(slot<=0 || slot>=state_slots_ || length<0 || bonus.device()!=device_ ||
     bonus.numel()!=1 || bonus.scalar_type()!=at::kLong)
    throw std::invalid_argument("invalid speculative future-map seed");
  c10::cuda::CUDAGuard guard(device_);
  auto stream=c10::cuda::getCurrentCUDAStream(device_.index());
  record(seq_lens_,stream);record(bonus_tokens_,stream);
  seq_lens_.narrow(0,slot,1).fill_(length);bonus_tokens_.narrow(0,slot,1).copy_(bonus.view({1}));
}
SpeculativeFutureMap::Inputs SpeculativeFutureMap::resolve(const at::Tensor& slots) const {
  validate_slots(slots);c10::cuda::CUDAGuard guard(device_);
  auto stream=c10::cuda::getCurrentCUDAStream(device_.index());
  record(seq_lens_,stream);record(bonus_tokens_,stream);
  return {seq_lens_.index_select(0,slots),bonus_tokens_.index_select(0,slots)};
}
SpeculativeFutureMap::Inputs SpeculativeFutureMap::resolve_for_prepare(
    const at::Tensor& slots,std::span<const std::int64_t> slots_cpu,
    bool needs_cpu_seq_lens) {
  auto result=resolve(slots);
  if(!needs_cpu_seq_lens)return result;
  if(slots_cpu.size()!=static_cast<std::size_t>(slots.numel()))
    throw std::invalid_argument("speculative future-map host row count differs");
  for(auto slot:slots_cpu)
    if(slot<0 || slot>=state_slots_)
      throw std::invalid_argument("invalid speculative future-map host row");
  c10::cuda::CUDAGuard guard(device_);
  if(!prepare_copy_stream_) {
    prepare_copy_stream_=c10::cuda::getStreamFromPool(false,device_.index());
    seq_lens_cpu_pinned_=at::empty({state_slots_},
        seq_lens_.options().device(at::kCPU).pinned_memory(true));
  }
  // The producer already orders publication/resolve. Gate only the leaf
  // copy stream; never synchronize the producer's later GPU work.
  prepare_ready_.record(c10::cuda::getCurrentCUDAStream(device_.index()));
  prepare_ready_.block(*prepare_copy_stream_);
  {
    c10::cuda::CUDAStreamGuard copy_guard(*prepare_copy_stream_);
    record(seq_lens_,*prepare_copy_stream_);
    seq_lens_cpu_pinned_.copy_(seq_lens_,true);
  }
  prepare_copy_stream_->synchronize();
  auto indices=at::tensor(std::vector<std::int64_t>(slots_cpu.begin(),slots_cpu.end()),at::kLong);
  result.seq_lens_cpu=seq_lens_cpu_pinned_.index_select(0,indices);
  result.seq_lens_sum=result.seq_lens_cpu.sum().item<std::int64_t>();
  return result;
}
std::size_t SpeculativeFutureMap::publish(const at::Tensor& slots,const at::Tensor& lengths,
    const at::Tensor& bonus,const at::Tensor& counts,const at::Tensor& tokens,
    const at::Tensor& logprobs,const at::Tensor& top_values,const at::Tensor& top_indices) {
  validate_slots(slots);const auto rows=slots.numel();
  for(const auto* x:{&lengths,&bonus,&counts})
    if(x->device()!=device_ || x->dim()!=1 || x->numel()!=rows ||
       (x->scalar_type()!=at::kLong && x->scalar_type()!=at::kInt))
      throw std::invalid_argument("invalid speculative future-map publication");
  if(tokens.device()!=device_ || tokens.dim()!=2 || tokens.size(0)!=rows || tokens.size(1)<1 || tokens.size(1)>width_ ||
     (tokens.scalar_type()!=at::kLong && tokens.scalar_type()!=at::kInt))
    throw std::invalid_argument("invalid speculative result token window");
  for(const auto* x:{&logprobs,&top_values,&top_indices})
    if(x->defined() && (x->device()!=device_ || x->dim()<2 || x->size(0)!=rows || x->size(1)!=tokens.size(1)))
      throw std::invalid_argument("invalid speculative result auxiliary rows");
  auto& b=buffers_[next_ticket_%buffers_.size()];
  if(b.busy)throw std::logic_error("speculative result buffer is still in flight");
  c10::cuda::CUDAGuard guard(device_);
  const auto forward=c10::cuda::getCurrentCUDAStream(device_.index());
  record(seq_lens_,forward);record(bonus_tokens_,forward);
  seq_lens_.index_copy_(0,slots,lengths.to(at::kLong));bonus_tokens_.index_copy_(0,slots,bonus.to(at::kLong));
  // Graph outputs are rewritten by the next replay. Own a device snapshot on
  // the producer stream before the leaf copy stream is allowed to read it.
  // Adaptive rounds can publish different widths while prior results remain
  // in flight. Keep the ring's maximum stride and own every borrowed output.
  const auto pad=[&](const at::Tensor& x) {
    if(!x.defined() || x.size(1)==width_)return x;
    auto shape=x.sizes().vec();shape[1]=width_;
    auto padded=at::zeros(shape,x.options());padded.narrow(1,0,x.size(1)).copy_(x);return padded;
  };
  b.device_values=at::cat({counts.to(at::kLong).unsqueeze(1),pad(tokens).to(at::kLong)},1);
  auto snapshot=[&](const at::Tensor& x) {
    if(!x.defined())return at::Tensor{};
    return x.size(1)==width_?x.clone():pad(x);
  };
  b.device_logprobs=snapshot(logprobs);b.device_top_values=snapshot(top_values);b.device_top_indices=snapshot(top_indices);
  const auto host=[&](const at::Tensor& x) {
    return x.defined() ? at::empty(x.sizes(),x.options().device(at::kCPU)
        .pinned_memory(is_pin_memory_available(device_))) : at::Tensor{};
  };
  b.logprobs=host(b.device_logprobs);b.top_values=host(b.device_top_values);b.top_indices=host(b.device_top_indices);
  const std::vector<std::pair<at::Tensor,at::Tensor>> copies{{b.host_values.narrow(0,0,rows),b.device_values},
      {b.logprobs,b.device_logprobs},{b.top_values,b.device_top_values},{b.top_indices,b.device_top_indices}};
  if(async_d2h_) {
    // The worker waits for the forward stream and keeps the captured tensors.
    b.host_copy=async_d2h_->submit([copies] {
      for(const auto& [h,d]:copies)if(d.defined())h.copy_(d,true);
    });
  } else {
    b.produced.record(forward);b.produced.block(copy_stream_);
    c10::cuda::CUDAStreamGuard copy_guard(copy_stream_);
    for(const auto& [h,d]:copies)if(d.defined()) {record(d,copy_stream_);h.copy_(d,true);}
    b.copy_done.record(copy_stream_);
  }
  b.rows=rows;b.busy=true;b.ticket=next_ticket_++;return b.ticket;
}
void SpeculativeFutureMap::wait(const Buffer& b) const {
  if(async_d2h_)b.host_copy->synchronize();else b.copy_done.synchronize();
}
SpeculativeFutureMap::Snapshot SpeculativeFutureMap::peek(std::size_t buffer) const {
  const auto& b=buffers_[buffer%buffers_.size()];
  if(!b.busy || b.ticket!=buffer)
    throw std::invalid_argument("stale speculative result buffer");
  wait(b);
  // Collection may retain the result after this ring slot is released.
  return {b.host_values.narrow(0,0,b.rows).clone(),b.logprobs,b.top_values,b.top_indices};
}
void SpeculativeFutureMap::release(std::size_t buffer) {
  auto& b=buffers_[buffer%buffers_.size()];
  if(!b.busy || b.ticket!=buffer)
    throw std::invalid_argument("stale speculative result release");
  wait(b);b.busy=false;b.host_copy.reset();
  b.device_values=at::Tensor{};b.device_logprobs=at::Tensor{};
  b.device_top_values=at::Tensor{};b.device_top_indices=at::Tensor{};
}
} // namespace qvac_grid
