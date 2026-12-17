#include "qvac_grid/models/deepseek_v41/deepseek_v41_request_cache.h"
#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"
#include <iostream>
#include <limits>
#include <numeric>
using namespace qvac_grid;
void check(bool v) { if(!v)throw std::runtime_error("V4.1 request cache invariant failed"); }
int main() {
 try {
  DeepseekV41PoolOptions o;
  o.compress_ratios={0,1,2};o.kv_source_layer_ids={1,2};
  o.head_dim=512;o.rope_dim=64;o.index_head_dim=128;o.window=128;
  auto sizing=deepseek_v41_pool_geometry(o);
  sizing.context_length=1024;sizing.max_running_requests=4;sizing.chunked_prefill_size=256;
  const DSV4PoolConfigurator configurator(sizing);
  (void)configurator.calculate_pool_sizes(1<<26);
  const auto pools=configurator.calculate_pool_sizes_from_max_tokens(1024);
  const DeepseekV41PoolSizes sizes{pools.max_total_num_tokens,pools.swa_max_total_num_tokens,
      4,configurator.c2_state_rows(4)};
  DeepseekV41KvPool pool(o,sizes,at::Device(at::kCPU));
  DeepseekV41RequestCache cache(pool,4,1024,sizes.full_tokens,sizes.swa_tokens,256,at::Device(at::kCPU));
  auto a=cache.begin(1,0);
  std::vector<std::int32_t> locations(512);std::iota(locations.begin(),locations.end(),256);
  RequestToTokenPool::RowWrite write{a,0,locations};cache.assign({&write,1});cache.commit(a,511);
  const auto ring_size = pool.pair_ring_size();
  const auto pending = pool.pair_state(2).narrow(0, ring_size, ring_size);
  const auto neighbor = pool.pair_state(2).narrow(0, 2 * ring_size, ring_size);
  pending.fill_(17);
  neighbor.fill_(23);
  check(cache.table()[1][510].item<int>()==766 && cache.length(a)==511 && cache.placed_length(a)==512);
  cache.end(a);
  check(pending.narrow(1, 0, o.head_dim).eq(0).all().item<bool>());
  check(pending.narrow(1, o.head_dim, o.head_dim)
            .eq(-std::numeric_limits<float>::infinity()).all().item<bool>());
  check(neighbor.eq(23).all().item<bool>());
  auto b=cache.begin(1,256);write.allocation=b;cache.assign({&write,1});
  check(a.generation!=b.generation && cache.length(b)==256);
  cache.commit(b,512);
  std::vector<std::int64_t> mapping(sizes.full_tokens+257,0);mapping.back()=-1;
  std::iota(mapping.begin()+256,mapping.begin()+512,256);
  cache.sync_mapping({.pages={1}},mapping);
  check(cache.mapping()[511].item<int>()==511 && cache.mapping()[-1].item<int>()==-1);
  int rejected=0;
  auto reject=[&](auto call) { try{call();}catch(const std::invalid_argument&){++rejected;} };
  reject([&]{cache.commit(a,512);});
  reject([&]{(void)cache.begin(1,0);});
  reject([&]{(void)cache.begin(2,255);});
  reject([&]{cache.commit(b,513);});
  reject([&]{cache.commit(b,511);});
  locations[1]=900;reject([&]{cache.assign({&write,1});});locations[1]=257;
  locations[0]=512;reject([&]{cache.assign({&write,1});});locations[0]=256;
  reject([&]{cache.sync_mapping({.pages={6}},mapping);});
  mapping[256]=sizes.swa_tokens+256;reject([&]{cache.sync_mapping({.pages={1}},mapping);});
  check(rejected==9 && cache.length(b)==512);
  std::vector<std::int32_t> canonical(512);std::iota(canonical.begin(),canonical.end(),512);
  RequestToTokenPool::RowWrite remap{b,0,canonical};cache.assign({&remap,1});
  check(cache.length(b)==512 && cache.placed_length(b)==512 && cache.table()[1][0].item<int>()==512 && cache.table()[1][511].item<int>()==1023);
  // The allocator may replace a speculative suffix after a clipped accept.
  cache.truncate(b,384);check(cache.length(b)==384 && cache.placed_length(b)==384);
  cache.end(b);auto c=cache.begin(1,0);check(cache.length(c)==0 && cache.placed_length(c)==0);cache.end(c);
  std::cout<<"V4.1 request cache: cached prefix, retraction, slot generations, pending pair reset, mapping and nine rejections pass\n";
 } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
