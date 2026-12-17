#include "qvac_grid/models/deepseek_v41/deepseek_v41_kv_pool.h"
#include <limits>
#include <stdexcept>
namespace qvac_grid {
namespace {
std::int64_t checked(__int128 v) {
  if(v<0 || v>std::numeric_limits<std::int64_t>::max())
    throw std::overflow_error("V4.1 pool size overflows int64");
  return static_cast<std::int64_t>(v);
}
std::int64_t aligned(std::int64_t v,std::int64_t a) {
  return checked((static_cast<__int128>(v)+a-1)/a*a);
}
}
DeepseekV41KvPool::DeepseekV41KvPool(DeepseekV41PoolOptions options,
    DeepseekV41PoolSizes sizes,const at::Device& device)
    :options_(std::move(options)),sizes_(sizes) {
  // Validate layout and source declarations before any allocation.
  const auto& o=options_;
  if(o.compress_ratios.empty() || o.page_size<=0 || o.page_size%128 || o.kv_page_alignment<=0 ||
     o.index_page_size<=0 || o.head_dim<=0 || o.rope_dim<0 || o.rope_dim>o.head_dim ||
     o.index_head_dim<=0 || o.index_head_dim%32 || o.speculative_num_draft_tokens<0 ||
     o.disaggregation_decode_extra_slots<0)
    throw std::invalid_argument("invalid V4.1 KV pool layout");
  for(auto ratio:o.compress_ratios)
    if(ratio<0 || ratio>2)throw std::invalid_argument("V4.1 target pools require compression ratios 0, 1 or 2");
  std::int64_t last=-1;
  for(auto id:o.kv_source_layer_ids) {
    if(id<=last || id>=static_cast<std::int64_t>(o.compress_ratios.size()) || o.compress_ratios[id]==0)
      throw std::invalid_argument("invalid V4.1 KV source layer ids");
    last=id;
  }
  if(o.kv_source_layer_ids.empty())throw std::invalid_argument("V4.1 target pools require a compressed KV source");
  if(sizes.full_tokens<=0 || sizes.swa_tokens<=0 || sizes.max_running_requests<=0 ||
     sizes.full_tokens%o.page_size || sizes.swa_tokens%o.page_size || o.page_size%(2*o.index_page_size))
    throw std::invalid_argument("invalid V4.1 physical pool capacities");
  const auto slots=checked(static_cast<__int128>(sizes.max_running_requests)+1+
      (o.disaggregation_decode?o.disaggregation_decode_extra_slots:0));
  const auto ring=pair_ring_size();
  const auto rows=aligned(checked(static_cast<__int128>(slots)*ring+ring+1),2);
  const auto n=o.compress_ratios.size();
  sources_.assign(n,-1); swa_.resize(n); compressed_.resize(n); index_.resize(n); state_.resize(n);
  std::int64_t previous[3]={-1,-1,-1};
  std::size_t next=0;
  for(std::size_t l=0;l<n;++l) {
    const auto r=o.compress_ratios[l];
    if(next<o.kv_source_layer_ids.size() && o.kv_source_layer_ids[next]==static_cast<std::int64_t>(l)) {
      previous[r]=l; ++next;
    }
    if(r) {
      if(previous[r]<0) throw std::invalid_argument("V4.1 compressed layer has no preceding source of its ratio");
      sources_[l]=previous[r];
      if(r==2 && sizes.c2_state_rows!=rows)
        throw std::invalid_argument("V4.1 pending-pair capacity disagrees with request slots");
    }
  }
  const auto bytes=at::TensorOptions().device(device).dtype(at::kByte);
  const auto packed=[&](std::int64_t tokens,std::int64_t page) {
    const auto pages=aligned(checked(static_cast<__int128>(tokens)+o.page_size),page)/page;
    const auto stride=aligned(checked(static_cast<__int128>(page)*(o.head_dim+o.rope_dim+8)),o.kv_page_alignment);
    checked(static_cast<__int128>(pages)*stride);
    return at::zeros({pages,stride},bytes);
  };
  for(std::size_t l=0;l<n;++l) {
    swa_[l]=packed(sizes.swa_tokens,o.page_size);
    if(sources_[l]!=static_cast<std::int64_t>(l)) continue;
    const auto r=o.compress_ratios[l];
    compressed_[l]=packed(sizes.full_tokens/r,o.page_size/r);
    const auto index_slots=aligned(checked((static_cast<__int128>(sizes.full_tokens)+o.page_size)/r+o.index_page_size),o.index_page_size);
    // FP4 index keys for packages with the SM100 FP4 indexer, FP8 otherwise.
    const auto index_key_bytes=o.fp4_index ? low_ratio_fp4_index_bytes_per_token(o.index_head_dim)
                                           : low_ratio_index_bytes_per_token(o.index_head_dim);
    index_[l]=at::zeros({index_slots/o.index_page_size,o.index_page_size*index_key_bytes},bytes);
    if(r==2) {
      state_[l]=at::empty({rows,2*o.head_dim},bytes.dtype(at::kFloat));
      state_[l].narrow(1,0,o.head_dim).zero_();
      state_[l].narrow(1,o.head_dim,o.head_dim).fill_(-std::numeric_limits<float>::infinity());
    }
  }
}
std::int64_t DeepseekV41KvPool::source_layer_of(std::int64_t l) const {
  if(l<0 || l>=static_cast<std::int64_t>(sources_.size())) throw std::out_of_range("V4.1 cache layer out of range");
  if(sources_[l]<0) throw std::invalid_argument("SWA-only layer has no compressed source");
  return sources_[l];
}
const at::Tensor& DeepseekV41KvPool::swa_buffer(std::int64_t l) const {
  const auto& t=swa_.at(l);
  layer_transfer_.wait(static_cast<std::size_t>(l));
  return t;
}
const at::Tensor& DeepseekV41KvPool::compressed_buffer(std::int64_t l) const {
  const auto& t=compressed_.at(source_layer_of(l));
  layer_transfer_.wait(static_cast<std::size_t>(l));
  return t;
}
const at::Tensor& DeepseekV41KvPool::indexer_buffer(std::int64_t l) const {
  const auto& t=index_.at(source_layer_of(l));
  layer_transfer_.wait(static_cast<std::size_t>(l));
  return t;
}
const at::Tensor& DeepseekV41KvPool::pair_state(std::int64_t l) const {
  const auto& t=state_.at(l);
  if(!t.defined()) throw std::invalid_argument("only ratio-2 source layers own pending-pair state");
  return t;
}
void DeepseekV41KvPool::check_slot(std::int64_t slot) const {
  if(slot<=0 || slot>sizes_.max_running_requests+(options_.disaggregation_decode?options_.disaggregation_decode_extra_slots:0))
    throw std::out_of_range("V4.1 request slot out of range");
}
void DeepseekV41KvPool::clear_request(std::int64_t slot) {
  check_slot(slot);
  for(auto& t:state_) if(t.defined()) {
    t.narrow(0,slot*pair_ring_size(),pair_ring_size()).narrow(1,0,options_.head_dim).zero_();
    t.narrow(0,slot*pair_ring_size(),pair_ring_size()).narrow(1,options_.head_dim,options_.head_dim).fill_(-std::numeric_limits<float>::infinity());
  }
}
void DeepseekV41KvPool::copy_request(std::int64_t from,std::int64_t to) {
  check_slot(from); check_slot(to);
  if(from==to) return;
  for(auto& t:state_) if(t.defined()) t.narrow(0,to*pair_ring_size(),pair_ring_size()).copy_(t.narrow(0,from*pair_ring_size(),pair_ring_size()));
}
void DeepseekV41KvPool::check_page(std::int64_t page) const {
  if(page<=0 || page>sizes_.full_tokens/options_.page_size)
    throw std::out_of_range("V4.1 compressed logical page out of range");
}
void DeepseekV41KvPool::clear_compressed_page(std::int64_t page) {
  check_page(page);
  for(std::size_t l=0;l<compressed_.size();++l) if(compressed_[l].defined()) {
    compressed_[l][page].zero_();
    const auto count=options_.page_size/options_.compress_ratios[l]/options_.index_page_size;
    index_[l].narrow(0,page*count,count).zero_();
  }
}
void DeepseekV41KvPool::copy_compressed_page(std::int64_t from,std::int64_t to) {
  check_page(from); check_page(to);
  if(from==to) return;
  for(std::size_t l=0;l<compressed_.size();++l) if(compressed_[l].defined()) {
    compressed_[l][to].copy_(compressed_[l][from]);
    const auto count=options_.page_size/options_.compress_ratios[l]/options_.index_page_size;
    index_[l].narrow(0,to*count,count).copy_(index_[l].narrow(0,from*count,count));
  }
}
std::uint64_t DeepseekV41KvPool::allocated_bytes() const {
  std::uint64_t total=0;
  for(const auto* tensors:{&swa_,&compressed_,&index_,&state_})
    for(const auto& t:*tensors) if(t.defined()) total+=t.nbytes();
  return total;
}
std::vector<DevicePoolInfo> DeepseekV41KvPool::get_device_pool_infos() const {
  std::vector<std::int64_t> layers;
  for (std::size_t layer = 0; layer < swa_.size(); ++layer) layers.push_back(layer);
  std::vector<DevicePoolInfo> result;
  result.push_back({"swa", "swa", std::move(layers),
                   PagedBufferInfo::from_buffers(swa_, options_.page_size, "v4")});
  // Writer layers are grouped in ratio order.
  // Readers alias those stores and must not receive duplicate host entries.
  for (const auto ratio : {1, 2}) {
    std::vector<std::int64_t> owners;
    std::vector<at::Tensor> kv, index;
    for (const auto layer : options_.kv_source_layer_ids) {
      if (options_.compress_ratios[layer] != ratio) continue;
      owners.push_back(layer);
      kv.push_back(compressed_[layer]);
      index.push_back(index_[layer]);
    }
    if (owners.empty()) continue;
    const auto name = std::string("deepseek_v4_c") + std::to_string(ratio);
    result.push_back({name, "kv", owners, PagedBufferInfo::from_buffers(
        std::move(kv), options_.page_size / ratio, "v4", ratio)});
    result.push_back({name + "_indexer", "kv", std::move(owners),
                     PagedBufferInfo::from_buffers(std::move(index),
                         options_.index_page_size, "index_fused", ratio)});
  }
  return result;
}
}  // namespace qvac_grid
