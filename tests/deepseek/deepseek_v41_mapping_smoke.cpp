#include "qvac_grid/models/deepseek_v41/deepseek_v41_request_cache.h"
#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"
#include <ATen/detail/CUDAHooksInterface.h>
#include <torch/cuda.h>
#include <algorithm>
#include <array>
#include <iostream>
using namespace qvac_grid;
int main(int argc, char**) {
 try {
  const bool gpu=argc>1;
  if(gpu && !torch::cuda::is_available()) {
    std::cout<<"QVAC_GRID_TEST_SKIPPED: CUDA unavailable\n";return 77;
  }
  const auto device = gpu ? at::Device(at::kCUDA, at::detail::getCUDAHooks().current_device())
                          : at::Device(at::kCPU);
  auto check=[](bool ok){if(!ok)throw std::runtime_error("V4.1 mapping regression");};
  // Target layers from the smoke checkpoint (draft layers excluded).
  DeepseekV41PoolOptions o;
  o.compress_ratios=std::vector<std::int64_t>(40,1);
  o.compress_ratios[0]=o.compress_ratios[1]=0;
  std::fill(o.compress_ratios.begin()+2,o.compress_ratios.begin()+20,2);
  o.kv_source_layer_ids={2,8,14,20};
  o.head_dim=512;o.rope_dim=64;o.index_head_dim=128;o.window=128;
  auto sizing=deepseek_v41_pool_geometry(o);
  sizing.context_length=4096;sizing.max_running_requests=16;sizing.chunked_prefill_size=2048;
  sizing.disable_radix_cache=true;
  // Synthetic memory profile at the smoke's 0.75 fraction. Once the user
  // limit binds, these FULL/SWA sizes are independent of free GPU memory.
  const double mem_fraction_static=0.75;
  const std::int64_t pre_load_available=80LL<<30,post_load_free=40LL<<30;
  const auto budget=post_load_free-static_cast<std::int64_t>(pre_load_available*(1-mem_fraction_static));
  const DSV4PoolConfigurator configurator(sizing);
  const auto pools=configurator.calculate_pool_sizes_from_max_tokens(
      std::min<std::int64_t>(16384,configurator.calculate_pool_sizes(budget).max_total_num_tokens));
  const auto requests=configurator.resolve_max_num_reqs(pools.max_total_num_tokens);
  const DeepseekV41PoolSizes sizes{pools.max_total_num_tokens,pools.swa_max_total_num_tokens,
      requests,configurator.c2_state_rows(requests)};
  check(configurator.swa_cap_tokens() && sizes.full_tokens==16384 && sizes.swa_tokens==16640 &&
        sizes.max_running_requests==16 && sizes.c2_state_rows==38);
  DeepseekV41KvPool pool(o,sizes,device);
  DeepseekV41RequestCache cache(pool,16,4096,sizes.full_tokens,sizes.swa_tokens,256,device);
  SWATokenToKVPoolAllocator allocator(sizes.full_tokens,sizes.swa_tokens,256,false);
  auto sync=[&] {
    cache.sync_mapping(allocator.take_mapping_update(),allocator.full_to_swa_index_mapping());
    auto actual=cache.mapping().cpu().contiguous();
    const auto expected=allocator.full_to_swa_index_mapping();
    check(std::equal(expected.begin(),expected.end(),actual.data_ptr<std::int64_t>()));
  };
  // Reset preserves the sentinel and puts the mirror back in sync.
  sync();sync();
  std::array<std::int64_t,1> prefix{0},length{120},last{-1};
  auto locations=allocator.alloc_extend(prefix,length,last,120);check(locations.has_value());
  sync();
  // The final data page, SWA addresses beyond FULL, and reset of old mappings.
  const std::array<std::int64_t,1> full{16639},swa{16895};
  allocator.set_full_to_swa_mapping(full,swa);sync();
  // The first update after reset clears the old final page and applies the
  // new allocations in the same update.
  allocator.clear();
  locations=allocator.alloc_extend(prefix,length,last,120);check(locations.has_value());
  sync();
  allocator.clear();sync();
  int rejected=0;
  auto reject=[&](std::int64_t page,std::vector<std::int64_t> mapping) {
    try {cache.sync_mapping({.pages={page}},mapping);}
    catch(const std::invalid_argument&){++rejected;}
  };
  auto span=allocator.full_to_swa_index_mapping();
  std::vector<std::int64_t> mapping(span.begin(),span.end());
  reject(-1,mapping);reject(66,mapping);
  mapping.back()=0;reject(65,mapping);mapping.back()=-1;
  mapping[256]=-1;reject(1,mapping);mapping[256]=16896;reject(1,mapping);
  mapping.pop_back();reject(1,mapping);check(rejected==6);
  std::cout<<"V4.1 smoke geometry FULL=16384 SWA=16640 slots=16 context=4096 fraction=0.75: startup, allocation, boundary, reset, sentinel and six rejections pass\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
