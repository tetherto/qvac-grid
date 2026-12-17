#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/layers/attention/dsa_kpool_plan.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/mem_cache/kv_cache_configurator.h"
#include "qvac_grid/models/glm5_next/glm5_next_memory.h"

#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace qvac_grid;
namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
template<class F> void rejects(F&& f) {
  bool rejected = false;
  try { f(); } catch (const std::exception&) { rejected = true; }
  require(rejected, "DSA pool accepted invalid storage operation");
}
std::vector<std::int64_t> ints(const json::Value& value) {
  std::vector<std::int64_t> result;
  for (const auto& x : value.array()) result.push_back(x.integer());
  return result;
}
template<class T> std::string array(const T& v) {
  std::string s = "[";
  for (const auto x : v) { if (s.size() > 1) s += ","; s += std::to_string(x); }
  return s + "]";
}
void smoke() {
  DsaKvPoolDescriptor d;
  d.size = 512; d.page_size = 256; d.kv_lora_rank = 7;
  d.index_head_dim = 128; d.index_kpool = 4; d.index_kpool_compress = true;
  d.tail_extra_slots = 3; d.max_running_requests = 4;
  d.layer_ids = {3, 7, 11}; d.skip_topk_layers = {false, true, false};
  DSATokenToKVPool pool(d, at::kCPU);
  require(pool.get_key_buffer(7).sizes() == at::IntArrayRef({768, 1, 7}), "latent KV shape");
  require(pool.get_index_k_with_scale_buffer(7).sizes() == at::IntArrayRef({0, 8448}), "skip-topk placeholder");
  require(pool.compress_tail_k(7).size(0) == 0, "skip-topk tail placeholder");
  auto keys = pool.index_key_view(3).view(at::kByte), scales = pool.index_scale_view(3);
  keys[1][63].fill_(0x38); scales[1][63].fill_(1.25);
  require(pool.get_index_k_with_scale_buffer(3)[1][8064].item<std::uint8_t>() == 0x38,
          "index key bytes must precede scales within a physical page");
  require(pool.get_index_k_with_scale_buffer(3)[1].narrow(0, 8192, 256)
      .view(at::kFloat)[63].item<float>() == 1.25, "index scale byte offset");
  auto row = at::tensor({2}, at::kLong);
  auto tail = at::arange(384, at::kFloat).to(at::kBFloat16).view({3, 128});
  pool.set_compress_tail_for_request(3, row, tail, -tail, 3, 6);
  require(at::equal(pool.compress_tail_k(3)[2][6], tail[0]) &&
          at::equal(pool.compress_tail_k(3)[2][0], tail[1]) &&
          at::equal(pool.compress_tail_score(3)[2][1], -tail[2]), "partial-tail ring wrap");
  auto before = pool.compress_tail_k(3).clone();
  pool.set_compress_tail_for_request(3, row, {}, {}, 0, 8);
  require(at::equal(before, pool.compress_tail_k(3)), "pool boundary must leave ring untouched");
  pool.get_key_buffer(3).narrow(0, 256, 256).fill_(9);
  const std::vector<std::int64_t> pages{1}, replacement{2};
  auto snapshot = pool.get_cpu_copy(pages, 2);
  pool.get_key_buffer(3).zero_(); pool.get_index_k_with_scale_buffer(3).zero_();
  pool.compress_tail_k(3).zero_(); pool.compress_tail_score(3).zero_();
  pool.load_cpu_copy(snapshot, replacement, 4);
  require(pool.get_key_buffer(3)[512][0][0].item<float>() == 9 &&
          pool.get_key_buffer(3)[256][0][0].item<float>() == 0, "latent retraction relocation");
  require(pool.index_key_view(3).view(at::kByte)[2][63][0].item<std::uint8_t>() == 0x38 &&
          pool.index_scale_view(3)[2][63][0].item<float>() == 1.25, "pooled index retraction relocation");
  require(at::equal(pool.compress_tail_k(3)[4], before[2]) &&
          at::equal(pool.compress_tail_score(3)[4][0], -tail[1]), "request tail retraction restore");
  rejects([&] { pool.move_kv_cache(row, row); });
  rejects([&] { (void)pool.get_key_buffer(4); });
  rejects([&] { (void)pool.get_cpu_copy(std::vector<std::int64_t>{0}, 2); });
  rejects([&] { pool.load_cpu_copy(snapshot, pages, 0); });
  auto invalid = snapshot; invalid.index_k[2] = at::zeros({2, 2}, at::kByte);
  auto untouched = pool.get_key_buffer(3).clone();
  rejects([&] { pool.load_cpu_copy(invalid, pages, 2); });
  require(at::equal(untouched, pool.get_key_buffer(3)), "invalid snapshot partially mutated pool");
  for (int i = 0; i < 4; ++i) {
    auto invalid_d = d;
    if (i == 0) invalid_d.dtype = at::kHalf;
    if (i == 1) invalid_d.page_size = 64;
    if (i == 2) invalid_d.index_kpool = 3;
    if (i == 3) invalid_d.layer_ids = {3, 3, 11};
    rejects([&] { DSATokenToKVPool invalid_pool(invalid_d, at::kCPU); });
  }
  // Unpooled cache relocation copies rows without overwriting neighbors.
  d.page_size = 64; d.size = 128; d.index_kpool = 1; d.index_kpool_compress = false;
  d.tail_extra_slots = 0;
  DSATokenToKVPool unpooled(d, at::kCPU);
  unpooled.get_key_buffer(3)[65].fill_(5);
  unpooled.index_key_view(3).view(at::kByte)[1][1].fill_(0x40);
  unpooled.index_scale_view(3)[1][1].fill_(2.5);
  unpooled.index_scale_view(3)[1][3].fill_(7);
  unpooled.move_kv_cache(at::tensor({66}, at::kLong), at::tensor({65}, at::kLong));
  require(unpooled.get_key_buffer(3)[66][0][0].item<float>() == 5 &&
          unpooled.index_key_view(3).view(at::kByte)[1][2][0].item<std::uint8_t>() == 0x40 &&
          unpooled.index_scale_view(3)[1][2][0].item<float>() == 2.5 &&
          unpooled.index_scale_view(3)[1][3][0].item<float>() == 7, "token relocation clobbered neighbor index bytes");
  rejects([] { (void)make_kpool_cpu_plan(std::vector<std::int64_t>{3},
      std::vector<std::int32_t>{4}, std::vector<std::int64_t>{1}, 4, 64); });
  // Ordinary attention-backend metadata uses shared request rows, including
  // reordered rows and graph padding row zero. Physical pages differ from
  // logical pages.
  RequestToTokenPool requests(4, 300, at::kCPU);
  const auto request = *requests.allocate_row(2);
  std::vector<std::int32_t> locations(257);
  for (std::int32_t i = 0; i < 257; ++i) locations[i] = 256 + i;
  requests.write(request, 0, locations);
  ForwardBatch batch;
  batch.forward_mode = ForwardMode::DECODE; batch.batch_size = 2;
  batch.seq_lens_cpu = {257, 1}; batch.req_pool_indices_cpu = {2, 0};
  batch.seq_lens = at::tensor({257, 1}, at::kLong);
  batch.req_pool_indices = at::tensor({2, 0}, at::kLong);
  auto metadata = DsaAttentionBackend::build_metadata(pool, requests, batch, 256);
  require(at::equal(metadata->cache_seqlens_int32, at::tensor({257, 1}, at::kInt)) &&
          at::equal(metadata->cu_seqlens_k, at::tensor({0, 257, 258}, at::kInt)), "DSA selected lengths lost unfinished tails");
  require(metadata->indexer.real_page_table[0][4].item<int>() == 8 &&
          metadata->indexer.pooled_real_page_table[0][1].item<int>() == 2,
          "DSA logical/physical index page mapping");
  batch.forward_mode = ForwardMode::EXTEND;
  batch.batch_size = 1; batch.seq_lens_cpu = {257}; batch.req_pool_indices_cpu = {2};
  batch.seq_lens = at::tensor({257}, at::kLong); batch.req_pool_indices = at::tensor({2}, at::kLong);
  batch.extend_seq_lens_cpu = std::vector<std::int32_t>{3};
  batch.extend_seq_lens = at::tensor({3}, at::kInt);
  metadata = DsaAttentionBackend::build_metadata(pool, requests, batch, 256);
  require(at::equal(metadata->expanded_seq_lens, at::tensor({255, 256, 257}, at::kInt)),
          "DSA causal extend lengths across logical page boundary");
  require(metadata->indexer.extend_plan.pool_n_from_tail == std::vector<std::int64_t>{2},
          "DSA extend plan lost prefix compression tail");
  // TRT-LLM NoPE stores raw, unit-scale FP8 while index keys/tails retain
  // their existing representations. Retraction must preserve all bytes.
  auto fp8d = pool.descriptor(); fp8d.dtype = at::kFloat8_e4m3fn;
  DSATokenToKVPool fp8(fp8d, at::kCPU);
  auto fp8bytes = fp8.get_key_buffer(3).view(at::kByte);
  fp8bytes.narrow(0, 256, 256).fill_(0x38);
  const auto fp8snapshot = fp8.get_cpu_copy(pages, 2);
  fp8bytes.zero_(); fp8.load_cpu_copy(fp8snapshot, replacement, 4);
  require(fp8bytes[512][0][0].item<std::uint8_t>() == 0x38 &&
          fp8bytes[256][0][0].item<std::uint8_t>() == 0, "FP8 retraction lost raw bytes");
  require(pool.memory_usage_bytes() - fp8.memory_usage_bytes() ==
      fp8d.layer_ids.size() * (fp8d.size + fp8d.page_size) * fp8d.kv_cache_dim(),
      "FP8 allocation must halve only latent KV bytes");
  // GLM-5 / V3.2 TRT-LLM layout: raw FP8 rows carry the RoPE tail too
  // (calculate_mla_kv_cache_dim returns kv_lora_rank + qk_rope_head_dim).
  fp8d.qk_rope_head_dim = 64;
  DSATokenToKVPool rope_fp8(fp8d, at::kCPU);
  require(rope_fp8.get_key_buffer(3).size(2) == fp8d.kv_lora_rank + 64 &&
          rope_fp8.get_key_buffer(3).scalar_type() == at::kFloat8_e4m3fn,
          "raw FP8 RoPE pool must store kv_lora_rank + qk_rope_head_dim rows");
  auto half = fp8d; half.dtype = at::kHalf;
  rejects([&] { DSATokenToKVPool unsupported(half, at::kCPU); });
}
}
int main(int argc, char** argv) {
  try {
    smoke();
    std::string line;
    while (std::getline(std::cin, line)) {
      const auto j = json::parse(line);
      if (argc == 2 && std::string_view(argv[1]) == "--model-layout") {
        auto d = glm5_next_dsa_pool_descriptor(Glm5NextConfig::from_json(j.at("config").string()),
            j.at("page_size").integer(), j.at("tail_extra").integer(),
            j.object().contains("nextn") && j.at("nextn").boolean());
        ModelMemoryLayout layout; layout.dsa_pool = d;
        std::cout << "{\"layers\":" << array(d.layer_ids) << ",\"skip\":" << array(d.skip_topk_layers)
                  << ",\"cell_bytes\":" << KVCacheConfigurator::compute_cell_size(layout)
                  << ",\"kv_dim\":" << d.kv_cache_dim() << ",\"index_dim\":" << d.index_head_dim
                  << ",\"factor\":" << d.index_kpool << ",\"compress\":" << d.index_kpool_compress
                  << ",\"tail_extra\":" << d.tail_extra_slots << ",\"size\":" << d.size
                  << ",\"requests\":" << d.max_running_requests << "}" << std::endl;
        continue;
      }
      DsaKvPoolDescriptor d;
      d.size = j.at("size").integer(); d.page_size = j.at("page_size").integer();
      d.kv_lora_rank = j.at("kv_lora_rank").integer();
      d.qk_rope_head_dim = j.at("rope_dim").integer(); d.index_head_dim = 128;
      d.index_kpool = j.at("kpool").integer(); d.index_kpool_compress = d.index_kpool > 1;
      d.tail_extra_slots = j.at("tail_extra").integer();
      d.max_running_requests = j.at("requests").integer();
      d.layer_ids = ints(j.at("layer_ids"));
      for (auto x : ints(j.at("skip"))) d.skip_topk_layers.push_back(x);
      DSATokenToKVPool pool(d, at::kCPU);
      ModelMemoryLayout layout;
      layout.dsa_pool = d;
      const auto cell_bytes = KVCacheConfigurator::compute_cell_size(layout);
      auto draft = d;
      const auto draft_layers = j.at("draft_layers").integer();
      draft.layer_ids.resize(draft_layers);
      std::iota(draft.layer_ids.begin(), draft.layer_ids.end(), 0);
      draft.skip_topk_layers.assign(draft_layers, false);
      layout.draft_dsa_pool = draft;
      const auto draft_cell_bytes = KVCacheConfigurator::compute_cell_size(layout, draft_layers);
      std::cout << "{\"bytes\":" << pool.memory_usage_bytes()
                << ",\"cell_bytes\":" << cell_bytes
                << ",\"draft_cell_bytes\":" << draft_cell_bytes << ",\"kv_shapes\":[";
      for (std::size_t i = 0; i < d.layer_ids.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << array(pool.get_key_buffer(d.layer_ids[i]).sizes());
      }
      std::cout << "],\"index_shapes\":[";
      for (std::size_t i = 0; i < d.layer_ids.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << array(pool.get_index_k_with_scale_buffer(d.layer_ids[i]).sizes());
      }
      std::cout << "],\"tail_shapes\":[";
      if (d.index_kpool_compress) for (std::size_t i = 0; i < d.layer_ids.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << array(pool.compress_tail_k(d.layer_ids[i]).sizes());
      }
      std::cout << "]";
      if (d.index_kpool > 1) {
        auto lens = ints(j.at("lengths")), qs64 = ints(j.at("queries")), rows = ints(j.at("rows"));
        std::vector<std::int32_t> qs(qs64.begin(), qs64.end());
        const auto p = make_kpool_cpu_plan(lens, qs, rows, d.index_kpool, d.index_page_size());
#define FIELD(name) std::cout << ",\"" #name "\":" << array(p.name)
        FIELD(pool_batch_idx); FIELD(pool_req); FIELD(pool_pool_id); FIELD(pool_n_from_tail);
        FIELD(pool_chunk_src); FIELD(pool_tail_logical_base); FIELD(tail_req);
        FIELD(tail_dst_logical_start); FIELD(tail_chunk_src); FIELD(tail_n_write);
        FIELD(ragged_q_len); FIELD(ragged_pool_pages); FIELD(cu_pages_excl); FIELD(cu_q_len_excl);
#undef FIELD
        std::cout << ",\"total_pool_pages\":" << p.total_pool_pages;
      }
      std::cout << "}" << std::endl;
    }
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
