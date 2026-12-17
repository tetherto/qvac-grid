// Real scheduler/cache ownership; the controller supplies delayed completion
// receipts, not tensor copies. CUDA payload correctness has a separate test.
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/scheduler/scheduler.h"
#include "hicache_test_controller.h"
#include <iostream>
#include <numeric>
using namespace qvac_grid;
using namespace hicache_test;

void batch_merge(bool overlap, bool mixed) {
  int loads = 0, dispatches = 0;
  AdmissionHooks hooks;
  hooks.match_prefix = [](Req& req) { req.host_hit_length = 16; };
  hooks.init_load_back = [&](Req&) -> std::optional<I> { ++loads; return 16; };
  hooks.ready_to_load_host_cache = [&] {
    check(loads == (dispatches == 0 ? 2 : 1), "loads were not batched after admission");
    loads = 0;
    return dispatches++;
  };
  SchedulerConfig config;
  config.enable_mixed_prefill_decode = mixed;
  if (mixed) config.prefill.chunked_prefill_size = 128;
  Scheduler scheduler(config, {}, hooks);
  ResourceObservation resources{.available_kv_tokens=1024,
      .available_request_slots=8, .available_prefill_workspace_tokens=1024};
  auto a = std::make_shared<Req>("a", std::vector<I>(33, 1), 8);
  auto b = std::make_shared<Req>("b", std::vector<I>(33, 2), 8);
  check(scheduler.submit(a) && scheduler.submit(b), "initial batch submit");
  auto first = *scheduler.get_next_batch_to_run(resources).batch_to_run;
  check(first.num_prefill_reqs == 2 && first.hicache_consumer_index == 0 && dispatches == 1,
        "two host hits need one dispatch");
  if (overlap) scheduler.merge_last_batch(first);
  (void)scheduler.complete_prefill(first, {{.rid="a", .token_id=8}, {.rid="b", .token_id=9}});
  auto c = std::make_shared<Req>("c", std::vector<I>(33, 3), 8);
  check(scheduler.submit(c), "second batch submit");
  auto second = *scheduler.get_next_batch_to_run(resources).batch_to_run;
  check(second.num_prefill_reqs == 1 && second.hicache_consumer_index == 1 && dispatches == 2,
        "next batch lost its independent transfer slot");
  if (mixed) {
    check(second.forward_mode == ForwardMode::MIXED, "missing mixed prefill/decode");
    (void)scheduler.complete_mixed(second, {{.rid="c", .token_id=10}},
        {{.rid="a", .token_id=11}, {.rid="b", .token_id=12}});
  } else {
    if (overlap) scheduler.merge_last_batch(second);
    (void)scheduler.complete_prefill(second, {{.rid="c", .token_id=10}});
  }
  auto decode = *scheduler.get_next_batch_to_run(resources).batch_to_run;
  check(decode.forward_mode == ForwardMode::DECODE && decode.reqs.size() == 3 &&
        decode.hicache_consumer_index == 0 && dispatches == 2,
        "merging prefills replaced the existing running consumer");
}

int main() {
  for (bool overlap : {false, true}) for (bool mixed : {false, true})
    batch_merge(overlap, mixed);
  int cycles = 0;
  for (int page : {1, 4}) for (int chunk : {0, 16})
  for (bool fail : {false, true}) for (bool cancel : {false, true})
  for (bool overlap : {false, true}) {
    HybridPrefixCacheConfig config;
    config.page_size = page;
    config.kv_slots = 256;
    HybridPrefixCache cache(config, {});
    auto owner = std::make_unique<Controller>();
    auto* controller = owner.get();
    owner->group = std::make_shared<HostPoolGroup>(std::vector<PoolEntry>{
        {"kv", std::make_shared<HostKVCache>(256, page), true, {}}});
    owner->allocate_full = [&](I count) {
      HybridCacheRequest reservation;
      (void)cache.prepare_extend({{&reservation, 0, count}});
      return ids(reservation.kv);
    };
    cache.tree()->init_hicache(std::move(owner), "write_through");
    std::vector<I> key(49); std::iota(key.begin(), key.end(), 100);
    for (int repeat = 0; repeat < 8; ++repeat) {
      HybridCacheRequest seed;
      cache.match(seed, key, 0);
      cache.admit(seed);
      (void)cache.prepare_extend({{&seed, 0, 32}});
      cache.release(seed, std::vector<I>(key.begin(), key.begin() + 32), true);
      cache.tree()->match_prefix(std::vector<I>(key.begin(), key.begin() + 16));
      cache.tree()->writing_check(true);
      check(cache.tree()->evict(EvictParams{.num_tokens=16}).num_tokens_evicted == 16,
            "fixture did not spill the leaf");

      HybridCacheRequest row;
      int dispatches = 0, load_attempts = 0, pending_loads = 0;
      bool admitted = false;
      AdmissionHooks hooks;
      hooks.match_prefix = [&](Req& req) {
        // Continuations already own their row and have no new host hit.
        if (admitted) return;
        req.num_matched_prefix_tokens = cache.match(row, key, 32);
        req.host_hit_length = row.host_hit_length;
      };
      hooks.lock_prefix = [&](Req&) {
        const auto anchor = row.last_node;
        const auto receipt = cache.lock_matched(row);
        return [&, anchor, receipt] {
          if (anchor) cache.tree()->dec_lock_ref(*anchor, receipt);
        };
      };
      hooks.init_load_back = [&](Req&) {
        ++load_attempts;
        return cache.init_load_back(row);
      };
      hooks.admit = [&](Req&) { cache.admit(row); admitted = true; };
      hooks.ready_to_load_host_cache = [&] {
        check(admitted, "dispatch preceded request admission");
        ++dispatches;
        pending_loads += static_cast<int>(controller->loads.size());
        return cache.tree()->ready_to_load_host_cache();
      };
      SchedulerConfig sc;
      sc.prefill.page_size = page;
      if (chunk) sc.prefill.chunked_prefill_size = chunk;
      Scheduler scheduler(sc, {}, hooks);
      auto req = std::make_shared<Req>("hit", key, 4);
      check(scheduler.submit(req), "submit failed");
      controller->fail_load = fail;
      ResourceObservation resources{.available_kv_tokens=256,
          .available_request_slots=8, .available_prefill_workspace_tokens=256};
      auto refused = resources; refused.available_request_slots = 0;
      check(!scheduler.get_next_batch_to_run(refused).batch_to_run && dispatches == 0,
            "empty admission dispatched a load");
      int batches = 0;
      bool final = false;
      bool released = false;
      while (!final) {
        auto plan = scheduler.get_next_batch_to_run(resources);
        check(bool(plan.batch_to_run), "prefill missing");
        auto batch = *plan.batch_to_run;
        check(batch.forward_mode == ForwardMode::EXTEND, "wrong forward mode");
        ++batches;
        check(dispatches == batches, "batch dispatched more than once");
        check(batch.hicache_consumer_index == (!fail && batches == 1 ? 0 : -1),
              "consumer index was lost or leaked to a continuation");
        check(controller->loads.empty(), "admitted load was not dispatched");
        const auto begin = batch.prefix_lens.at(0), length = batch.extend_lens.at(0);
        (void)cache.prepare_extend({{&row, begin, length}});
        final = begin + length == static_cast<I>(key.size());
        if (cancel && batches == 1) {
          (void)scheduler.abort_request(req->rid);
          check(cache.tree()->node_view(*row.last_node).full_lock_ref > 0,
                "cancellation released active request ownership");
        }
        if (overlap) scheduler.merge_last_batch(batch);
        std::vector<PrefillResult> results;
        if (final) results.push_back({.rid=req->rid, .token_id=77});
        (void)scheduler.complete_prefill(batch, results);
        if (cancel) {
          cache.release(row, key, false);
          released = true;
          if (!fail)
            check(cache.tree()->transfers_in_flight(), "cancelled request dropped the outstanding load receipt");
          break;
        }
      }
      check(load_attempts == 1 && pending_loads == (fail ? 0 : 1),
            "load admission/dispatch count changed");
      if (!cancel) {
        const int before = dispatches;
        auto decode = scheduler.get_next_batch_to_run(resources);
        check(decode.batch_to_run && decode.batch_to_run->forward_mode == ForwardMode::DECODE,
              "prefill did not become a decode batch");
        check(dispatches == before, "decode dispatched prefill loads");
        const int expected = (!fail && batches == 1) ? 0 : -1;
        check(decode.batch_to_run->hicache_consumer_index == expected,
              "empty running batch did not adopt its prefill consumer");
      }
      if (!fail) {
        check(cache.tree()->transfers_in_flight(), "pending load receipt lost before completion");
        cache.tree()->loading_check(1);
      }
      if (!released) cache.release(row, key, false);
      cache.tree()->evict(EvictParams{.num_tokens=256});
      cache.tree()->evict_host(256);
      check(cache.available_kv() == 256 && cache.reset(), "batch/cancel/reuse leaked slots");
      ++cycles;
    }
  }
  std::cout << "HiCache batch dispatch: " << cycles << " ownership cycles passed\n";
}
