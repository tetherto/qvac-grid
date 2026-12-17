#include "qvac_grid/models/deepseek_v41/deepseek_v41_request_cache.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/mem_cache/kv_cache_configurator.h"
#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"
#include <algorithm>
#include <unordered_set>

namespace qvac_grid {
DeepseekV41RequestCache::DeepseekV41RequestCache(DeepseekV41KvPool& storage,
    std::int64_t requests,std::int64_t context,std::int64_t full,
    std::int64_t swa,std::int64_t page,const at::Device& device)
    :storage_(&storage),rows_(KVCacheConfigurator::configure(MemoryPoolBuildConfig{
        .device=device,.max_running_requests=requests,.context_length=context}).requests),context_(context),
     full_(full),swa_(swa),page_(page),states_(requests+1) {
  if(page<=0 || page%2 || full<=0 || swa<=0 || full%page || swa%page)
    throw std::invalid_argument("invalid V4.1 request-cache geometry");
  mapping_=at::zeros({full+page+1},at::TensorOptions().dtype(at::kLong).device(device));
  mapping_[-1].fill_(-1);
}
void DeepseekV41RequestCache::validate(const RequestSlotAllocation& row) const {
  if(!rows_->active(row) || !states_.at(row.slot).active)throw std::invalid_argument("stale V4.1 request-cache lease");
}
RequestSlotAllocation DeepseekV41RequestCache::begin(std::int64_t slot,std::int64_t prefix) {
  // Prefix cache nodes end on full pages. A ratio-2 pair is complete there,
  // so no request-local pending half must be copied from the old owner.
  if(prefix<0 || prefix>context_ || prefix%page_)
    throw std::invalid_argument("V4.1 cached prefix must end on a page boundary");
  auto& state = states_.at(slot);
  if (state.active) throw std::invalid_argument("V4.1 request-cache slot is already active");
  bool owns = false;
  std::optional<RequestSlotAllocation> row;
  if (rows_->active({slot,rows_->generations().at(slot)})) row=rows_->allocation(slot);
  else { row=rows_->allocate_row(slot); owns=true; }
  if(!row)throw std::invalid_argument("V4.1 request-cache slot is already active");
  try { storage_->clear_request(slot); }
  catch(...) { if(owns)rows_->release_rows({*row});throw; }
  state={prefix,{},owns,true};
  return *row;
}
void DeepseekV41RequestCache::assign(std::span<const RequestToTokenPool::RowWrite> writes) {
  std::unordered_set<std::int64_t> seen;
  for(const auto& w:writes) {
    validate(w.allocation);
    const auto& state=states_.at(w.allocation.slot);
    if(!seen.insert(w.allocation.slot).second || w.start<0 ||
       w.start>static_cast<std::int64_t>(state.locations.size()) ||
       w.token_locations.size()>static_cast<std::uint64_t>(context_-w.start))
      throw std::invalid_argument("invalid V4.1 request-cache placement extent");
    for(std::size_t i=0;i<w.token_locations.size();++i) {
      const auto loc=w.token_locations[i];
      const auto pos=w.start+static_cast<std::int64_t>(i);
      if(loc<page_ || loc>=full_+page_ || loc%page_!=pos%page_)
        throw std::invalid_argument("V4.1 placement is outside the full pool or misaligned");
      if(pos%page_) {
        const auto previous=i?w.token_locations[i-1]:state.locations.at(pos-1);
        if(loc!=previous+1)throw std::invalid_argument("V4.1 physical page is not contiguous");
      }
      // cache_unfinished_req can canonicalize an already-computed prefix
      // onto the radix tree's equivalent physical pages. The scheduler owns
      // that remap; this mirror must update its row even below the committed
      // length. Geometry and lease checks still apply to every write.
    }
  }
  std::vector<RequestToTokenPool::RowWrite> owned;
  for(const auto& w:writes)if(states_.at(w.allocation.slot).owns_request)owned.push_back(w);
  if(!owned.empty())rows_->write(owned);
  for(const auto& w:writes) {
    auto& locations=states_.at(w.allocation.slot).locations;
    locations.resize(std::max(locations.size(),static_cast<std::size_t>(w.start)+w.token_locations.size()));
    std::copy(w.token_locations.begin(),w.token_locations.end(),locations.begin()+w.start);
  }
}
void DeepseekV41RequestCache::commit(const RequestSlotAllocation& row,std::int64_t length) {
  validate(row);auto& state=states_.at(row.slot);
  if(length<state.length || length>static_cast<std::int64_t>(state.locations.size()))
    throw std::invalid_argument("V4.1 commit is outside the placed sequence");
  state.length=length;
}
std::int64_t DeepseekV41RequestCache::length(const RequestSlotAllocation& row) const {
  validate(row);return states_.at(row.slot).length;
}
std::int64_t DeepseekV41RequestCache::placed_length(const RequestSlotAllocation& row) const {
  validate(row);return static_cast<std::int64_t>(states_.at(row.slot).locations.size());
}
void DeepseekV41RequestCache::truncate(const RequestSlotAllocation& row,std::int64_t length) {
  validate(row);auto& state=states_.at(row.slot);
  if(length<0 || length>state.length)throw std::invalid_argument("V4.1 truncation exceeds committed KV");
  state.length=length;state.locations.resize(length);
}
void DeepseekV41RequestCache::end(const RequestSlotAllocation& row) {
  validate(row);storage_->clear_request(row.slot);
  if(states_.at(row.slot).owns_request)rows_->release_rows({row});
  states_.at(row.slot)={};
}
void DeepseekV41RequestCache::sync_mapping(const SwaMappingUpdate& update,
    std::span<const std::int64_t> mapping) {
  if(mapping.size()!=static_cast<std::uint64_t>(mapping_.numel()))
    throw std::invalid_argument("V4.1 allocator mapping capacity mismatch");
  // The mapping includes padding page 0 and a trailing -1 for last_loc=-1.
  const auto& pages = update.pages;
  const auto entries=static_cast<std::int64_t>(mapping.size());
  const auto end=[&](std::int64_t page) {
    return std::min((page+1)*page_,entries);
  };
  for(auto page:pages) {
    if(page<0 || page>(entries-1)/page_)
      throw std::invalid_argument("V4.1 dirty mapping page outside pool");
    for(auto i=page*page_;i<end(page);++i) {
      const auto value=mapping[i];
      if(i==entries-1 ? value!=-1 : (value<0 || value>=swa_+page_))
        throw std::invalid_argument("V4.1 mapping outside SWA pool or invalid sentinel");
    }
  }
  if(update.reset) {
    if(mapping.back()!=-1)
      throw std::invalid_argument("V4.1 mapping has an invalid sentinel");
    mapping_.narrow(0,0,entries-1).zero_();
  }
  if(pages.empty())return;
  std::vector<std::int64_t> indices,values;
  indices.reserve(pages.size()*page_);values.reserve(pages.size()*page_);
  for(auto page:pages)for(auto i=page*page_;i<end(page);++i) {
    indices.push_back(i);values.push_back(mapping[i]);
  }
  mapping_.index_copy_(0,host_tensor(indices,at::kLong,mapping_.device()),
                      host_tensor(values,at::kLong,mapping_.device()));
}
}  // namespace qvac_grid
