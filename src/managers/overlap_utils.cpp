#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/utils/host_tensor.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <unordered_set>

namespace qvac_grid {
bool decide_needs_cpu_seq_lens(std::span<AttentionBackend* const> backends,
    bool enable_two_batch_overlap, bool is_ngram) {
  if (enable_two_batch_overlap || is_ngram) return true;
  return std::any_of(backends.begin(), backends.end(), [](const auto* backend) {
    return backend && backend->needs_cpu_seq_lens;
  });
}

FutureMap::FutureMap(const at::Device& device, std::int64_t size) {
  if (size < 2) throw std::invalid_argument("FutureMap requires a request pool and padding row");
  output_tokens_buf = at::empty({size}, at::TensorOptions().device(device).dtype(at::kLong));
}
FutureMap::FutureMap(const at::Device& device, std::int64_t size,
    bool needs_cpu_seq_lens, int prepare_stream_priority) : FutureMap(device, size) {
  needs_cpu_seq_lens_ = needs_cpu_seq_lens;
  new_seq_lens_buf = at::empty_like(output_tokens_buf);
  if (device.is_cuda()) {
    c10::cuda::CUDAGuard guard(device);
    new_seq_lens_cpu_pinned_ = at::empty({size},
        new_seq_lens_buf.options().device(at::kCPU).pinned_memory(true));
    fwd_prepare_d2h_stream_ = c10::cuda::getStreamFromPool(prepare_stream_priority, device.index());
  }
}
FutureMap::~FutureMap() {
  // The mirror is private, and must outlive its last asynchronous copy.
  try { if (fwd_prepare_d2h_stream_) fwd_prepare_d2h_stream_->synchronize(); }
  catch (...) {}
}
void FutureMap::publish(const at::Tensor& indices, const at::Tensor& lengths) {
  if (indices.size(0) == 0) return;  // A DP idle step does not arm the event.
  TORCH_CHECK(new_seq_lens_buf.defined(), "length publication requires a speculative FutureMap");
  new_seq_lens_buf.index_put_({indices}, lengths.to(new_seq_lens_buf.scalar_type()));
  if (new_seq_lens_buf.is_cuda()) {
    if (!publish_ready_) publish_ready_ = std::make_unique<at::cuda::CUDAEvent>();
    publish_ready_->record(c10::cuda::getCurrentCUDAStream(new_seq_lens_buf.get_device()));
  }
}
std::optional<FutureMap::SeqLens> FutureMap::resolve_seq_lens_cpu(
    const at::Tensor& indices, std::span<const std::int64_t> host_indices,
    bool stream_ordered) {
  if (!indices.defined()) return std::nullopt;
  TORCH_CHECK(new_seq_lens_buf.defined(), "length resolution requires a speculative FutureMap");
  if (publish_ready_ && !stream_ordered)
    publish_ready_->block(c10::cuda::getCurrentCUDAStream(new_seq_lens_buf.get_device()));
  SeqLens result{new_seq_lens_buf.index({indices}), {}, std::nullopt};
  if (!needs_cpu_seq_lens_) return result;
  if (!fwd_prepare_d2h_stream_ || !publish_ready_) {
    result.seq_lens_cpu = result.seq_lens.cpu();
  } else {
    publish_ready_->block(*fwd_prepare_d2h_stream_);
    {
      c10::cuda::CUDAStreamGuard guard(*fwd_prepare_d2h_stream_);
      c10::cuda::CUDACachingAllocator::recordStream(
          new_seq_lens_buf.storage().data_ptr(), *fwd_prepare_d2h_stream_);
      new_seq_lens_cpu_pinned_.copy_(new_seq_lens_buf, true);
    }
    fwd_prepare_d2h_stream_->synchronize();
    result.seq_lens_cpu = new_seq_lens_cpu_pinned_.index({at::tensor(
        std::vector<std::int64_t>(host_indices.begin(), host_indices.end()), at::kLong)});
  }
  result.seq_lens_sum = result.seq_lens_cpu.sum().item<std::int64_t>();
  return result;
}
void FutureMap::stash_bonus_tokens(const at::Tensor& indices, const at::Tensor& tokens) {
  if (indices.dim()!=1 || indices.scalar_type()!=at::kLong ||
      indices.device()!=output_tokens_buf.device() || tokens.dim()!=1 ||
      tokens.numel()!=indices.numel() || tokens.device()!=indices.device())
    throw std::invalid_argument("FutureMap publication rows/dtype/device differ");
  output_tokens_buf.index_copy_(0, indices, tokens.to(at::kLong));
}
std::optional<FutureMap::SeqLens> FutureMap::resolve_seq_lens_cpu(
    SpecInput* input, std::span<const std::int64_t> host_indices, bool stream_ordered) {
  if (!input) return std::nullopt;
  return resolve_seq_lens_cpu(input->overlap_relay().future_indices, host_indices, stream_ordered);
}
void FutureMap::resolve_spec_extras(SpecInput* input) {
  if (!input) return;  // A prefill has no draft input.
  auto view = input->overlap_relay();
  // The scheduler installs the handle before this call; a missing handle is an
  // error, unlike resolve_seq_lens_cpu's bootstrap.
  TORCH_CHECK(view.future_indices.defined(), "speculative relay has no future indices");
  if (view.future_indices.size(0) == 0) return;
  if (view.future_indices.is_cuda())
    c10::cuda::CUDACachingAllocator::recordStream(view.future_indices.storage().data_ptr(),
        c10::cuda::getCurrentCUDAStream(view.future_indices.get_device()));
  view.bonus_tokens = output_tokens_buf.index({view.future_indices});
}
void FutureMap::stash_bonus_tokens(const at::Tensor& indices, SpecInput& next) {
  stash_bonus_tokens(indices, next.overlap_relay().bonus_tokens);
}
void resolve_forward_inputs(ForwardBatch& batch, FutureMap& future,
                            std::span<const std::int64_t> seeds) {
  if (seeds.size()!=batch.req_pool_indices_cpu.size() || seeds.empty())
    throw std::invalid_argument("decode seed rows differ from request indices");
  std::vector<std::int64_t> seed_slots, seed_values;
  for (std::size_t i=0;i<seeds.size();++i) {
    const auto slot=batch.req_pool_indices_cpu[i];
    if (slot<=0 || slot>=future.output_tokens_buf.numel() || seeds[i]<-1)
      throw std::invalid_argument("invalid decode seed or request pool index");
    if (seeds[i]>=0) {seed_slots.push_back(slot);seed_values.push_back(seeds[i]);}
  }
  if (!seed_slots.empty())
    future.stash_bonus_tokens(host_tensor(seed_slots,at::kLong,batch.device),
                              host_tensor(seed_values,at::kLong,batch.device));
  batch.input_ids=future.output_tokens_buf.index_select(0,batch.req_pool_indices);
}

OverlapDecodeRelay::OverlapDecodeRelay(const at::Device& device, std::int64_t size, Sampler& sampler)
    :device_(device),capacity_(size-1),sampler_(sampler),future_map_(device,size) {
  auto host=at::TensorOptions().device(at::kCPU).dtype(at::kLong)
                .pinned_memory(is_pin_memory_available(device));
  for (auto& b:buffers_) {
    b.host_metadata=at::empty({3*capacity_},host);
    b.metadata=at::empty({3*capacity_},host.device(device).pinned_memory(false));
    b.host_tokens=at::empty({capacity_},host);
  }
  // The async D2H copy worker under Confidential Computing (this relay exists
  // only for overlap scheduling).
  if (device.is_cuda() && is_confidential_compute()) {
    async_d2h_worker_=std::make_unique<AsyncD2HCopyWorker>(device);
    std::cerr<<"NVIDIA Confidential Computing (CC) detected: using async D2H copy worker to preserve overlap scheduling.\n";
  }
}
OverlapDecodeRelay::Buffer& OverlapDecodeRelay::buffer(const DecodeStep& step) {
  auto& b=buffers_[step.buffer%buffers_.size()];
  if (!b.busy || b.ticket!=step.buffer)
    throw std::logic_error("decode step buffer is stale or already collected");
  return b;
}
DecodeStep OverlapDecodeRelay::launch(std::span<const std::int64_t> slots,
    std::span<const std::int64_t> positions,std::span<const std::int64_t> seeds,
    std::span<const std::int64_t> tracks,const SamplingBatchInfo* sampling,const Forward& forward,
    const DecodeInput* input,const ScheduleBatch* mlp_sync) {
  const auto count=static_cast<std::int64_t>(slots.size());
  if (mlp_sync && (mlp_sync->forward_mode!=ForwardMode::DECODE ||
                   mlp_sync->batch_size()!=slots.size() || !mlp_sync->global_num_tokens))
    throw std::invalid_argument("MLP-synchronized decode step differs from its synced batch");
  if (input) {
    input->validate(slots.size(),device_);
    if (std::any_of(seeds.begin(),seeds.end(),[](auto seed){return seed!=-1;}))
      throw std::invalid_argument("device decode input rows must not carry host seeds");
  }
  if (count<1 || count>capacity_ || positions.size()!=slots.size() || seeds.size()!=slots.size() ||
      (!tracks.empty() && tracks.size()!=slots.size()))
    throw std::invalid_argument("overlap decode inputs have inconsistent rows or exceed the request pool");
  std::unordered_set<std::int64_t> seen;
  for (std::size_t i=0;i<slots.size();++i)
    if (slots[i]<=0 || slots[i]>capacity_ || positions[i]<0 || seeds[i]<-1 || !seen.insert(slots[i]).second)
      throw std::invalid_argument("invalid or duplicate overlap decode row");
  auto& b=buffers_[next_ticket_%buffers_.size()];
  if (b.busy) throw std::logic_error("decode step buffer is still in flight");
  auto host=b.host_metadata.narrow(0,0,3*count).view({3,count});
  std::copy(slots.begin(),slots.end(),host[0].data_ptr<std::int64_t>());
  std::copy(positions.begin(),positions.end(),host[1].data_ptr<std::int64_t>());
  auto* lengths=host[2].data_ptr<std::int64_t>();
  for (std::size_t i=0;i<slots.size();++i) lengths[i]=positions[i]+1;
  auto metadata=b.metadata.narrow(0,0,3*count).view({3,count});
  metadata.copy_(host,device_.is_cuda());
  ForwardBatch batch;
  batch.forward_mode=ForwardMode::DECODE;batch.device=device_;batch.batch_size=count;
  batch.decode_inputs_from_device=true;
  batch.req_pool_indices_cpu.assign(slots.begin(),slots.end());
  batch.seq_lens_cpu.assign(lengths,lengths+count);
  for (auto length:batch.seq_lens_cpu) batch.seq_lens_sum+=length;
  batch.req_pool_indices=metadata[0];batch.positions=metadata[1];batch.seq_lens=metadata[2];
  if (!tracks.empty()) {
    batch.mamba_track_indices_cpu=std::vector<std::int64_t>(tracks.begin(),tracks.end());
    std::vector<bool> mask;std::vector<std::uint8_t> values;
    for (auto slot:tracks) {mask.push_back(slot>=0);values.push_back(slot>=0);}
    batch.mamba_track_mask_cpu=std::move(mask);
    batch.mamba_track_indices=host_tensor(*batch.mamba_track_indices_cpu,at::kLong,device_);
    batch.mamba_track_mask=host_tensor(values,at::kByte,device_).to(at::kBool);
  }
  if (mlp_sync) batch.init_mlp_sync_fields(*mlp_sync,count);
  if (input) future_map_.stash_bonus_tokens(batch.req_pool_indices,input->token_ids);
  resolve_forward_inputs(batch,future_map_,seeds);
  auto output=forward(batch);
  DecodeStep step;
  step.can_run_graph=output.can_run_graph;
  step.state_slots=batch.req_pool_indices_cpu;step.positions.assign(positions.begin(),positions.end());
  step.track_slots.assign(tracks.begin(),tracks.end());step.buffer=next_ticket_++;
  if (input) step.input=*input;
  step.logits=output.logits_output.next_token_logits.reshape({count,-1}).to(at::kFloat).contiguous();
  b.ticket=step.buffer;b.busy=true;
  if (sampling) sample(step,*sampling);
  return step;
}
void OverlapDecodeRelay::sample(DecodeStep& step,const SamplingBatchInfo& sampling) {
  auto& b=buffer(step);
  if (step.sample || !step.logits.defined()) throw std::logic_error("decode step was already sampled");
  const auto count=static_cast<std::int64_t>(step.state_slots.size());
  step.sample=sampler_.launch(step.logits,sampling,b.host_tokens.narrow(0,0,count),&b.ready,
                              async_d2h_worker_.get());
  future_map_.stash_bonus_tokens(b.metadata.narrow(0,0,count),step.sample->token_ids);
}
std::vector<SampledToken> OverlapDecodeRelay::collect(DecodeStep& step) {
  auto& b=buffer(step);
  if (!step.sample) throw std::logic_error("decode step was not sampled");
  auto result=sampler_.collect(*step.sample);
  b.busy=false;step.sample.reset();return result;
}
} // namespace qvac_grid
