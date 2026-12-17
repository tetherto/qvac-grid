#pragma once

// KV allocation for DeepSeek tests that drive the model without the
// scheduler: a HybridPrefixCache with FULL + SWA over the pool's
// SWATokenToKVPoolAllocator serves the pool's reserve() (an extend of the
// row to the requested length), as the serving runtime's scheduler side does
// before each forward. Nothing is cached in the tree and no SWA slot is
// freed while a row lives, so a test may rerun a row from position 0.

#include "qvac_grid/models/deepseek_v4/deepseek_v4_request_cache.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"

#include <cstdint>
#include <exception>
#include <span>
#include <unordered_map>

namespace qvac_grid::test {

class DeepseekTestKvAllocator final {
 public:
  explicit DeepseekTestKvAllocator(DeepseekV4TokenToKvPool& pool)
      : pool_(pool), cache_(make_config(pool), HybridStateOps{
                                                   [](std::int32_t, std::int32_t) {},
                                                   [](std::int32_t) {}}) {
    pool_.sync_mapping(*cache_.swa_allocator());
    pool_.set_reserve_hook(
        [this](const DeepseekV4RequestAllocation& allocation,
               std::int64_t target_length) { return extend(allocation, target_length); });
  }
  DeepseekTestKvAllocator(const DeepseekTestKvAllocator&) = delete;
  DeepseekTestKvAllocator& operator=(const DeepseekTestKvAllocator&) = delete;
  ~DeepseekTestKvAllocator() { pool_.set_reserve_hook({}); }

  // Gives the row's locations back and releases it.
  void release(const DeepseekV4RequestAllocation& allocation) {
    const auto found = rows_.find(allocation.request.slot);
    if (found != rows_.end()) {
      cache_.release(found->second, {}, false);
      rows_.erase(found);
    }
    pool_.release(allocation);
  }

 private:
  static HybridPrefixCacheConfig make_config(const DeepseekV4TokenToKvPool& pool) {
    const std::int64_t page = pool.layout().page_size;
    HybridPrefixCacheConfig config;
    config.kv_slots = pool.page_count() * page;
    config.page_size = page;
    config.sliding_window_size = pool.layout().sliding_window;
    config.swa_kv_slots = pool.swa_page_count() * page;
    // The radix cache frees out-of-window SWA only when it inserts or
    // decodes, which these tests never ask for.
    config.enable_radix = true;
    return config;
  }

  bool extend(const DeepseekV4RequestAllocation& allocation, std::int64_t target_length) {
    HybridCacheRequest& row = rows_[allocation.request.slot];
    const auto have = static_cast<std::int64_t>(row.kv.size());
    if (have >= target_length) return true;
    try {
      (void)cache_.prepare_extend({{&row, have, target_length - have}});
    } catch (const std::exception&) {
      return false;
    }
    pool_.assign_locations(allocation, have,
                           std::span<const std::int32_t>(row.kv).subspan(
                               static_cast<std::size_t>(have)));
    pool_.sync_mapping(*cache_.swa_allocator());
    return true;
  }

  DeepseekV4TokenToKvPool& pool_;
  HybridPrefixCache cache_;
  std::unordered_map<std::int64_t, HybridCacheRequest> rows_;
};

}  // namespace qvac_grid::test
