#pragma once
#include "qvac_grid/models/deepseek_v41/deepseek_v41_kv_pool.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"

namespace qvac_grid {
struct SwaMappingUpdate;
// Scheduler-owned FULL+SWA placement, mirrored on one model rank. No page is
// allocated or freed here: HybridPrefixCache owns pages, this class owns rows.
class DeepseekV41RequestCache {
 public:
  DeepseekV41RequestCache(DeepseekV41KvPool& storage,
      std::int64_t requests, std::int64_t context, std::int64_t full_tokens,
      std::int64_t swa_tokens, std::int64_t page_size, const at::Device& device);
  RequestSlotAllocation begin(std::int64_t slot, std::int64_t prefix);
  void assign(std::span<const RequestToTokenPool::RowWrite> writes);
  void commit(const RequestSlotAllocation& row, std::int64_t length);
  void truncate(const RequestSlotAllocation& row, std::int64_t length);
  void end(const RequestSlotAllocation& row);
  void sync_mapping(const SwaMappingUpdate& update,
                    std::span<const std::int64_t> mapping);
  std::int64_t length(const RequestSlotAllocation& row) const;
  std::int64_t placed_length(const RequestSlotAllocation& row) const;
  const at::Tensor& table() const { return rows_->req_to_token(); }
  const std::shared_ptr<RequestToTokenPool>& request_pool() const { return rows_; }
  const at::Tensor& mapping() const { return mapping_; }
 private:
  void validate(const RequestSlotAllocation& row) const;
  DeepseekV41KvPool* storage_;
  std::shared_ptr<RequestToTokenPool> rows_;
  std::int64_t context_,full_,swa_,page_;
  at::Tensor mapping_;
  struct State { std::int64_t length{}; std::vector<std::int32_t> locations; bool owns_request = false; bool active = false; };
  std::vector<State> states_;
};
}  // namespace qvac_grid
