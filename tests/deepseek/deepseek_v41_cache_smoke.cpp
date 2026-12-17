#include "qvac_grid/models/deepseek_v41/deepseek_v41_kv_pool.h"
#include <iostream>
#include <stdexcept>
using namespace qvac_grid;
void check(bool v) { if(!v) throw std::runtime_error("V4.1 cache invariant failed"); }
int main() {
 try {
  DeepseekV41PoolOptions o;
  o.compress_ratios={0,0,1,2,1,2,1,2,1,2}; o.kv_source_layer_ids={2,3,6,7};
  o.head_dim=512; o.rope_dim=64; o.index_head_dim=128; o.window=128;
  auto sizing=deepseek_v41_pool_geometry(o);
  sizing.context_length=4096; sizing.max_running_requests=4; sizing.chunked_prefill_size=256;
  const DSV4PoolConfigurator configurator(sizing);
  (void)configurator.calculate_pool_sizes(1<<26);
  const auto pools=configurator.calculate_pool_sizes_from_max_tokens(1024);
  const DeepseekV41PoolSizes sizes{pools.max_total_num_tokens,pools.swa_max_total_num_tokens,
      4,configurator.c2_state_rows(4)};
  DeepseekV41KvPool pool(o,sizes,at::Device(at::kCPU));
  check(pool.source_layer_of(4)==2 && pool.source_layer_of(9)==7);
  check(pool.compressed_buffer(4).data_ptr()==pool.compressed_buffer(2).data_ptr());
  check(pool.indexer_buffer(5).data_ptr()==pool.indexer_buffer(3).data_ptr());
  check(pool.compressed_buffer(6).data_ptr()!=pool.compressed_buffer(2).data_ptr());
  // One FP8 code per channel and one FP32 scale per token.
  const auto index_page_bytes = o.index_page_size * (o.index_head_dim + 4);
  check(pool.indexer_buffer(2).sizes()==at::IntArrayRef({21,index_page_bytes}));
  check(pool.indexer_buffer(3).sizes()==at::IntArrayRef({11,index_page_bytes}));
  check(pool.compressed_buffer(2).size(0)==5 && pool.compressed_buffer(3).size(0)==6);
  check(pool.pair_state(3).size(0)==sizes.c2_state_rows);
  pool.pair_state(3).narrow(0,2,2).fill_(7);
  pool.copy_request(1,4); pool.clear_request(1);
  check(pool.pair_state(3)[8][0].item<float>()==7);
  check(pool.pair_state(3)[2][0].item<float>()==0);
  check(pool.pair_state(3)[2][512].item<float>()==-std::numeric_limits<float>::infinity());
  pool.compressed_buffer(2)[1].fill_(9);
  pool.indexer_buffer(2).narrow(0,4,4).fill_(13);
  pool.copy_compressed_page(1,4); pool.clear_compressed_page(1);
  check(pool.compressed_buffer(4)[4][0].item<int>()==9);
  check(pool.indexer_buffer(4)[16][0].item<int>()==13);
  check(pool.indexer_buffer(4)[4][0].item<int>()==0);
  // Verify actual allocation against the sizing model, including dummy SWA page.
  const auto expected=static_cast<double>(configurator.c2_state_fixed_bytes(4))+
      configurator.swa_fixed_bytes()+sizes.full_tokens*configurator.bytes_per_full_token()+
      configurator.low_ratio_kv_padding_bytes(sizes.full_tokens)+o.page_size*configurator.bytes_per_swa_token();
  check(pool.allocated_bytes()==static_cast<std::uint64_t>(expected));
  int rejected=0;
  try { pool.clear_request(0); } catch(const std::out_of_range&) { ++rejected; }
  try { pool.copy_compressed_page(1,5); } catch(const std::out_of_range&) { ++rejected; }
  try { (void)pool.pair_state(5); } catch(const std::invalid_argument&) { ++rejected; }
  try { (void)pool.compressed_buffer(0); } catch(const std::invalid_argument&) { ++rejected; }
  o.kv_source_layer_ids={3,6,7};
  try { DeepseekV41KvPool invalid(o,sizes,at::Device(at::kCPU)); } catch(const std::invalid_argument&) { ++rejected; }
  check(rejected==5);
  std::cout<<"V4.1 physical cache: alias, capacity, copy, release, accounting and five rejections pass\n";
 } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
