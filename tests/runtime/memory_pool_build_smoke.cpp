#include "qvac_grid/mem_cache/kv_cache_configurator.h"
#include "qvac_grid/mem_cache/allocation_sizing.h"
#include "qvac_grid/mem_cache/paged_sequence_allocator.h"
#include <iostream>
#include <stdexcept>

using namespace qvac_grid;
namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
template<class F> void rejects(F fn) {
  try { fn(); } catch (const std::exception&) { return; }
  throw std::runtime_error("invalid pool configuration was accepted");
}
void check_speculative_row_headroom() {
  MemoryPoolBuildConfig config;
  config.max_running_requests = 1;
  config.context_length = 32;
  config.max_total_tokens = 64;
  config.layout.kv_page_size = 1;
  config.layout.kv_head_dim = 8;
  constexpr std::int64_t width = 4;
  const auto capacity = req_to_token_capacity(config.context_length, 1, width, width);
  config.layout.request_row_capacity = capacity;
  auto target = KVCacheConfigurator::configure(config);
  config.request_pool = target.requests;
  config.layout.request_row_capacity.reset();
  auto draft = KVCacheConfigurator::configure(config);
  auto lease = target.requests->allocate();
  require(lease.has_value(), "cannot allocate a speculative request");
  // A request stops four tokens below the public limit. Its last verify
  // still reserves two draft windows from the committed prefix.
  const auto start = config.context_length - width - 1;
  const std::vector<std::int32_t> locations{25, 26, 27, 28, 29, 30, 31, 32};
  lease->write(start, locations);
  const auto row_end = capacity - static_cast<std::int64_t>(locations.size());
  for (const auto& pool : {target.paged, draft.paged}) {
    // Attention keeps the public context; only the rows are wider.
    require(pool->max_context_length() == config.context_length,
            "attention width is not the public context");
    require(pool->request_row_capacity() == capacity, "paged row lost verify headroom");
    PagedSequenceAllocator allocator(*pool);
    auto sequence = allocator.allocate_external_sequence(lease->slot());
    require(sequence.has_value(), "cannot borrow speculative request row");
    allocator.assign_locations(*sequence, start, locations, true);
    allocator.assign_locations(*sequence, row_end, locations, true);
    rejects([&] { allocator.assign_locations(*sequence, row_end + 1, locations, true); });
  }
  rejects([&] { lease->write(capacity, locations); });
  config.layout.request_row_capacity = config.context_length - 1;
  rejects([&] { KVCacheConfigurator::configure(config); });
  config.layout.request_row_capacity = capacity + 1;
  rejects([&] { KVCacheConfigurator::configure(config); });
}
}
int main() {
  try {
    check_speculative_row_headroom();
    MemoryPoolBuildConfig config;
    config.device=at::kCPU;config.max_running_requests=3;config.context_length=16;
    config.max_total_tokens=32;config.recurrent_slots=3;
    config.layout.kv_page_size=4;config.layout.kv_head_dim=8;
    auto target=KVCacheConfigurator::configure(config);
    config.request_pool=target.requests;
    auto draft=KVCacheConfigurator::configure(config);
    require(target.requests==draft.requests,"draft did not borrow the target request pool");
    require(target.paged->state_to_token().data_ptr()==target.requests->req_to_token().data_ptr() &&
        draft.paged->state_to_token().data_ptr()==target.requests->req_to_token().data_ptr(),
        "backend keeps a duplicate device request table");
    auto lease=target.requests->allocate();
    require(lease.has_value(),"scheduler could not allocate a row");
    auto allocation=target.requests->allocation(lease->slot());
    lease->write(0,{4,5,6});
    PagedSequenceAllocator target_allocator(*target.paged),draft_allocator(*draft.paged);
    auto target_row=target_allocator.allocate_external_sequence(lease->slot());
    auto draft_row=draft_allocator.allocate_external_sequence(lease->slot());
    require(target_row && draft_row,"backend row bookkeeping failed");
    require(target.requests->req_to_token()[lease->slot()][2].item<int>()==6,
        "backend begin erased scheduler placement");
    const std::vector<std::int32_t> locations{4,5,6};
    target_allocator.assign_locations(*target_row,0,locations,true);
    draft_allocator.assign_locations(*draft_row,0,locations,true);
    draft_allocator.commit(*draft_row,3);
    draft_allocator.truncate(*draft_row,1);
    draft_allocator.release(*draft_row);
    draft_allocator.clear();
    require(target.requests->active(allocation) && target.requests->mapped_token_count()==3 &&
        target.paged->state_to_token()[lease->slot()][2].item<int>()==6,
        "draft lifecycle changed scheduler ownership or target locations");
    target_allocator.release(*target_row);
    lease->cancel();
    rejects([&]{target.requests->allocation(allocation.slot);});
    auto reused=target.requests->allocate();
    require(reused && reused->generation()!=allocation.generation &&
        target.requests->req_to_token()[reused->slot()].count_nonzero().item<int>()==0,
        "row reuse retained stale mappings or generation");
    config.max_running_requests=2;
    rejects([&]{KVCacheConfigurator::configure(config);});
    config.max_running_requests=3;config.context_length=17;
    rejects([&]{KVCacheConfigurator::configure(config);});
    config.context_length=16;config.kda_layers=2;
    config.kda_state=KDAStateDescriptor{24,3,2,4,4,at::kBFloat16,at::kFloat};
    auto hybrid=KVCacheConfigurator::configure(config);
    require(hybrid.recurrent && hybrid.recurrent->capacity()==3,"shared KDA pool construction failed");
    // Target verify snapshots belong to the shared configurator, whether a
    // draft uses a linear block or an EAGLE tree. Explicit rows include padding;
    // the default keeps the existing caller's capacity contract.
    config.kda_state.reset(); config.kda_layers=0;
    auto& layout=config.layout;
    layout.gated_delta_layers=2; layout.gated_delta_conv_width=12;
    layout.gated_delta_conv_length=3; layout.gated_delta_value_heads=2;
    layout.gated_delta_value_dim=4; layout.gated_delta_key_dim=4;
    for (auto rows : {0,4,9}) for (auto width : {1,4,16}) for (auto topk : {1,2,4}) {
      layout.speculative_verify_rows=rows; layout.speculative_verify_steps=width;
      layout.speculative_verify_topk=topk;
      auto pools=KVCacheConfigurator::configure(config);
      const auto expected=rows ? rows : config.max_running_requests;
      require(pools.recurrent->speculative_rows()==expected &&
          pools.recurrent->speculative_steps()==width, "verify snapshot geometry differs");
      const auto slot=pools.recurrent->register_gdn_layer(12,3,2,4,4,
          layout.gated_delta_conv_dtype,layout.gated_delta_state_dtype);
      require(pools.recurrent->gdn_intermediate_temporal(slot).sizes()==
          at::IntArrayRef({expected,width,2,4,4}), "verify snapshot shape differs");
      // Re-reservation verifies top-k as well as rows/width without inspecting
      // the pool's internal layout. A different tree must be rejected.
      pools.recurrent->reserve_speculative(expected,width,topk);
      rejects([&]{pools.recurrent->reserve_speculative(expected,width,topk+1);});
    }
    layout.speculative_verify_steps=0;
    require(!KVCacheConfigurator::configure(config).recurrent->speculative_reserved(),
        "feature-off construction allocated verify snapshots");
    std::cout<<"PASS shared pool construction, target/draft identity, scheduler writes and lease lifecycle\n";
    return 0;
  } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
