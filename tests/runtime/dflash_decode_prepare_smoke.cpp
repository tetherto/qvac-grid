#include "qvac_grid/speculative/dflash_info_v2.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/scheduler/scheduler.h"
#include <c10/core/InferenceMode.h>
#include <iostream>

using namespace qvac_grid;

namespace {
void lifecycle(std::int64_t page, bool swa, bool radix) {
  HybridPrefixCacheConfig config;
  config.kv_slots = 8192;
  config.page_size = page;
  config.enable_radix = radix;
  if (swa) { config.sliding_window_size = 64; config.swa_kv_slots = 4096; }
  else config.mamba_slots = 8;
  int copies = 0;
  HybridPrefixCache cache(config, {[&](auto, auto) { ++copies; }, [](auto) {}});
  const auto available = cache.available_kv(), available_swa = cache.available_swa();
  std::vector<HybridCacheRequest> requests(2);
  std::vector<HybridCacheRequest*> rows{&requests[0], &requests[1]};
  std::vector<std::vector<std::int64_t>> keys{
      std::vector<std::int64_t>(257, 1), std::vector<std::int64_t>(383, 2)};
  std::vector<HybridExtendRow> extend;
  ScheduleBatch batch;
  batch.forward_mode = ForwardMode::DECODE;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto prefix = cache.match(*rows[i], keys[i], keys[i].size() - 1);
    cache.admit(*rows[i]);
    extend.push_back({rows[i], prefix, static_cast<std::int64_t>(keys[i].size()) - prefix});
    batch.reqs.push_back(std::make_shared<Req>());
  }
  (void)cache.prepare_extend(extend);
  const auto working0 = requests[0].mamba, working1 = requests[1].mamba;
  const auto tracks0 = requests[0].ping_pong, tracks1 = requests[1].ping_pong;
  const auto copies_before = copies;
  const std::vector<std::int64_t> top{0, 7}, seqlens{258, 384};
  auto input_owner = std::make_shared<DFlashDraftInputV2>();
  auto& input = *input_owner;
  SpecDecodePreparation preparation{cache, rows, top, seqlens};
  preparation.block_size = 8; preparation.row_capacity = 2048;
  preparation.headroom_pages = 2;
  preparation.tokens_fit = [&](auto needed) {
    return needed <= cache.available_kv() && (!swa || needed <= cache.available_swa());
  };
  int publications = 0;
  std::vector<std::vector<std::int32_t>> previous;
  for (auto* row : rows) previous.push_back(row->kv);
  for (int iteration = 0; iteration < 3; ++iteration) {
    batch.seq_lens = {-17}; batch.seq_lens_sum = -17;
    const auto previous_next = input.nxt_kv_lens_cpu;
    preparation.publish_locations = [&] {
      ++publications;
      TORCH_CHECK(batch.seq_lens == std::vector<std::int64_t>{-17} && batch.seq_lens_sum == -17,
          "host lengths published before request-table writes");
      TORCH_CHECK(input.nxt_kv_lens_cpu.is_same(previous_next), "next bounds published too soon");
      for (std::size_t i = 0; i < rows.size(); ++i) {
        TORCH_CHECK(rows[i]->decode_batch_idx == iteration, "counter advanced before publication");
        TORCH_CHECK(rows[i]->kv.size() >= rows[i]->kv_committed_len + 16, "insufficient reserve");
        TORCH_CHECK(std::equal(previous[i].begin(), previous[i].end(), rows[i]->kv.begin()),
            "existing physical locations changed");
      }
    };
    batch.spec_info = input_owner;
    const auto prepared = batch.prepare_for_spec_decode(preparation);
    TORCH_CHECK(batch.seq_lens == std::vector<std::int64_t>({257, 383}) && batch.seq_lens_sum == 640,
        "reserved lengths replaced committed lengths");
    TORCH_CHECK(input.max_top_k == 7 && !input.uniform_top_k_value, "sampling summary differs");
    for (std::size_t i = 0; i < rows.size(); ++i) {
      TORCH_CHECK(rows[i]->decode_batch_idx == iteration + 1, "decode counter not advanced");
      TORCH_CHECK(prepared.nxt_kv_lens_cpu[i].item<std::int64_t>() == rows[i]->kv.size(),
          "physical allocation disagrees with next bounds");
      if (iteration) TORCH_CHECK(rows[i]->kv == previous[i], "zero-demand preparation grew allocation");
      previous[i] = rows[i]->kv;
    }
    if (iteration && swa)
      TORCH_CHECK(requests[0].swa_evicted_seqlen > 0 && requests[1].swa_evicted_seqlen > 0,
          "SWA eviction was not run before decode allocation");
  }
  TORCH_CHECK(publications == 3 && copies == copies_before &&
      requests[0].mamba == working0 && requests[1].mamba == working1 &&
      requests[0].ping_pong == tracks0 && requests[1].ping_pong == tracks1,
      "preparation altered recurrent state ownership");
  for (std::size_t i = 0; i < rows.size(); ++i) cache.release(*rows[i], keys[i], false);
  TORCH_CHECK(cache.available_kv() == available && cache.available_swa() == available_swa,
      "reserved KV was not returned at request release");
}

void failure_and_idle() {
  HybridPrefixCacheConfig config;
  config.kv_slots = 16; config.enable_radix = false;
  HybridPrefixCache cache(config, {[](auto, auto) {}, [](auto) {}});
  HybridCacheRequest request;
  cache.match(request, {}, 0); cache.admit(request);
  (void)cache.prepare_extend({{&request, 0, 3}});
  std::vector<HybridCacheRequest*> rows{&request};
  const std::vector<std::int64_t> top{1};
  SpecDecodePreparation preparation{cache, rows, top, {}};
  preparation.block_size = 64; preparation.row_capacity = 256;
  bool published = false;
  preparation.publish_locations = [&] { published = true; };
  auto input_owner = std::make_shared<DFlashDraftInputV2>();
  auto& input = *input_owner;
  input.nxt_kv_lens_cpu = at::tensor({42}, at::kInt); input.nxt_kv_lens_sum = 42;
  ScheduleBatch batch;
  batch.reqs.push_back(std::make_shared<Req>());
  batch.seq_lens = {-1}; batch.seq_lens_sum = -1;
  batch.spec_info = input_owner;
  bool rejected = false;
  try { batch.prepare_for_spec_decode(preparation); }
  catch (const std::runtime_error&) { rejected = true; }
  TORCH_CHECK(rejected && !published && request.decode_batch_idx == 0 &&
      batch.seq_lens == std::vector<std::int64_t>{-1} && batch.seq_lens_sum == -1 &&
      input.nxt_kv_lens_cpu.item<int>() == 42 && input.nxt_kv_lens_sum == 42,
      "failed allocation published decode state");
  batch.reqs.clear();
  preparation.block_size = 0; preparation.publish_locations = {};
  const auto idle = batch.prepare_for_spec_decode(preparation);
  TORCH_CHECK(!idle.nxt_kv_lens.defined() && batch.seq_lens_sum == -1 &&
      input.nxt_kv_lens_sum == 42, "idle preparation changed state");
  cache.release(request, {}, false);
}
}  // namespace

int main() {
  try {
    c10::InferenceMode inference;
    for (auto page : {1, 64}) for (bool swa : {false, true}) for (bool radix : {false, true})
      lifecycle(page, swa, radix);
    failure_and_idle();
    std::cout << "DFLASH decode preparation: 8 pool/cache layouts, OOM and idle pass\n";
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
