// HybridPrefixCache recurrent-slot ownership with and without the radix
// cache. The mamba extra buffer (the ping-pong track pair) is allocated only
// with the radix cache, and without it the pool has one slot per running
// request (mamba ratio 1): a pool of N slots then serves N requests and
// nothing is tracked. With the radix cache each request also holds the pair.
//
// With a sliding window, with and without the radix cache (disabled UnifiedRadixCache):
// the full-to-SWA mapping accessors for the owner of its device mirror, and a
// speculative verify step that allocates ahead and gives everything back at
// release.

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/mem_cache/allocation_sizing.h"
#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/sampling/grammar_accept.h"

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

std::vector<std::int64_t> prompt(std::int64_t salt, std::int64_t length) {
  std::vector<std::int64_t> tokens;
  for (std::int64_t i = 0; i < length; ++i) tokens.push_back(1000 * salt + i + 1);
  return tokens;
}

// Admits and prefills `requests` requests of 100 tokens together on a pool of
// `mamba_slots` recurrent slots, runs one decode step and releases them.
void run(bool radix, std::int64_t requests, std::int64_t mamba_slots) {
  const std::string mode = radix ? "radix" : "no radix";
  qvac_grid::HybridPrefixCacheConfig config;
  config.kv_slots = 64 * 64;
  config.page_size = 64;
  config.mamba_slots = mamba_slots;
  config.enable_radix = radix;
  qvac_grid::HybridPrefixCache cache(
      config, qvac_grid::HybridStateOps{[](std::int32_t, std::int32_t) {}, [](std::int32_t) {}});
  expect(cache.tracks_checkpoints() == radix, mode + ": tracks checkpoints");

  constexpr std::int64_t kLength = 100;
  std::vector<qvac_grid::HybridCacheRequest> state(static_cast<std::size_t>(requests));
  std::vector<std::vector<std::int64_t>> keys;
  std::vector<qvac_grid::HybridExtendRow> rows;
  for (std::int64_t i = 0; i < requests; ++i) {
    keys.push_back(prompt(i, kLength));
    auto& request = state[static_cast<std::size_t>(i)];
    const std::int64_t prefix = cache.match(request, keys.back(), kLength - 1);
    cache.admit(request);
    rows.push_back({&request, prefix, kLength - prefix});
  }
  qvac_grid::HybridExtendPlan plan;
  try {
    plan = cache.prepare_extend(rows);
  } catch (const std::exception& error) {
    expect(false, mode + ": " + std::to_string(requests) + " requests on " +
                      std::to_string(mamba_slots) + " recurrent slots: " + error.what());
    return;
  }
  const std::int64_t per_request = radix ? 3 : 1;
  expect(cache.available_mamba() == mamba_slots - per_request * requests,
         mode + ": recurrent slots held per request");
  for (std::int64_t i = 0; i < requests; ++i) {
    const auto& request = state[static_cast<std::size_t>(i)];
    expect(request.mamba > 0, mode + ": working slot");
    expect((request.ping_pong[0] > 0 && request.ping_pong[1] > 0) == radix,
           mode + ": ping-pong track pair only with the radix cache");
    if (!radix) {
      expect(plan.track_slots[static_cast<std::size_t>(i)] == 0 &&
                 plan.track_seqlens[static_cast<std::size_t>(i)] == -1,
             mode + ": extend rows track nothing");
    }
  }

  std::vector<qvac_grid::HybridCacheRequest*> decode_rows;
  for (auto& request : state) decode_rows.push_back(&request);
  const qvac_grid::HybridDecodePlan decode = cache.prepare_decode(decode_rows);
  if (!radix) {
    for (const bool tracked : decode.track_mask) expect(!tracked, mode + ": decode rows track nothing");
  }
  cache.complete_decode(decode_rows, decode);
  for (std::int64_t i = 0; i < requests; ++i)
    cache.release(state[static_cast<std::size_t>(i)], keys[static_cast<std::size_t>(i)], false);
  expect(cache.available_mamba() == mamba_slots, mode + ": every recurrent slot comes back");
}

// One request of 100 tokens on a hybrid SWA cache (page 64, window 128):
// the mapping pages its allocations write, a verify step of 6 positions with
// a reserve of 12, the commit of 3 and a release without insert.
void run_swa(bool radix, int reject_at = -1) {
  const std::string mode = radix ? "swa radix" : "swa disabled radix";
  qvac_grid::HybridPrefixCacheConfig config;
  config.kv_slots = 16 * 64;
  config.page_size = 64;
  config.sliding_window_size = 128;
  config.swa_kv_slots = 8 * 64;
  config.enable_radix = radix;
  config.decode_alloc_reserve = 12;
  qvac_grid::HybridPrefixCache cache(
      config, qvac_grid::HybridStateOps{[](std::int32_t, std::int32_t) {}, [](std::int32_t) {}});
  expect(cache.supports_prefix_sharing() == radix, mode + ": sharing follows disable flag");
  expect(cache.tree() != nullptr, mode + ": enabled and disabled use UnifiedRadixCache");
  expect(cache.swa_allocator() != nullptr, mode + ": SWA allocator");
  const auto initial = cache.take_mapping_update();
  expect(initial.reset && initial.pages.empty(), mode + ": initial mapping reset");
  const auto clean = cache.take_mapping_update();
  expect(!clean.reset && clean.pages.empty(), mode + ": mapping reset was consumed");

  qvac_grid::HybridCacheRequest request;
  const std::vector<std::int64_t> key = prompt(7, 100);
  const std::int64_t prefix = cache.match(request, key, 99);
  cache.admit(request);
  (void)cache.prepare_extend({{&request, prefix, 100 - prefix}});
  const std::span<const std::int64_t> mapping = cache.full_to_swa_index_mapping();
  for (const std::int32_t slot : request.kv)
    expect(mapping[static_cast<std::size_t>(slot)] != 0, mode + ": extend slot has an SWA peer");
  const auto extend = cache.take_mapping_update();
  expect(!extend.reset && extend.pages.size() == 2, mode + ": the extend writes its two pages");

  const std::vector<std::int64_t> seqlens{101};
  const qvac_grid::HybridVerifyPlan plan = cache.prepare_verify({&request}, 6, seqlens);
  // page_aligned_decode_alloc_lens: ceil_page(100 + 12).
  expect(request.kv.size() == 128, mode + ": verify allocates ahead to a page");
  expect(plan.out_cache_loc.size() == 1 && plan.out_cache_loc[0].size() == 6 &&
             std::equal(plan.out_cache_loc[0].begin(), plan.out_cache_loc[0].end(),
                        request.kv.begin() + 100),
         mode + ": verify positions from the committed length");
  expect(request.decode_batch_idx == 1, mode + ": verify counts as a decode step");
  struct Grammar {
    int reject_at;
    int accepted = 0;
    void accept(std::uint32_t) {
      if (accepted == reject_at) throw qvac_grid::GrammarAcceptError("invalid token");
      ++accepted;
    }
    bool terminated() const { return false; }
  } grammar{reject_at};
  const auto retained = qvac_grid::accept_grammar_tokens(&grammar, {1, 2, 3});
  const auto count = static_cast<std::int64_t>(retained.tokens.size());
  expect(count == (reject_at < 0 ? 3 : reject_at), mode + ": retained grammar prefix");
  cache.complete_verify({&request}, plan, {count});
  expect(request.kv_committed_len == 100 + count && request.kv.size() == 128,
         mode + ": the commit keeps the KV allocated ahead");
  cache.release(request, key, false);
  expect(cache.available_kv() == config.kv_slots && cache.available_swa() == config.swa_kv_slots,
         mode + ": release frees the row and the KV allocated ahead");
}

// The pending final result owns its pages until collection. A next decode
// that cannot fit must wait for it rather than attempting allocation or
// retracting another row. Exercise real full/SWA allocators without a GPU.
void run_overlap_capacity(bool swa, bool speculative, std::int64_t prompt_len) {
  qvac_grid::HybridPrefixCacheConfig config;
  config.page_size = 4;
  config.kv_slots = speculative ? 16 : 8;
  config.mamba_slots = swa ? 0 : 2;
  config.enable_radix = false;
  config.decode_alloc_reserve = speculative ? 6 : 0;
  if (swa) {
    config.sliding_window_size = 16;
    config.swa_kv_slots = config.kv_slots;
  }
  qvac_grid::HybridPrefixCache cache(
      config, {[](std::int32_t, std::int32_t) {}, [](std::int32_t) {}});
  qvac_grid::HybridCacheRequest finishing, live;
  const auto first_key = prompt(1, prompt_len), second_key = prompt(2, prompt_len);
  (void)cache.match(finishing, first_key, prompt_len - 1);
  (void)cache.match(live, second_key, prompt_len - 1);
  cache.admit(finishing);
  cache.admit(live);
  (void)cache.prepare_extend({{&finishing, 0, prompt_len}, {&live, 0, prompt_len}});
  const std::vector<qvac_grid::HybridCacheRequest*> rows{&finishing, &live};
  std::optional<qvac_grid::HybridVerifyPlan> pending_verify;
  std::optional<qvac_grid::HybridDecodePlan> pending_decode;
  if (speculative) {
    const std::vector<std::int64_t> lengths{prompt_len + 1, prompt_len + 1};
    const auto first = cache.prepare_verify(rows, 3, lengths);
    pending_verify = cache.prepare_verify(rows, 3, lengths);
    cache.complete_verify(rows, first, {3, 3});
  } else {
    const std::vector<std::int64_t> lengths{prompt_len + 1, prompt_len + 1};
    pending_decode = cache.prepare_decode(rows, lengths);
  }
  const auto needed = qvac_grid::decode_kv_tokens_required(
      live.kv_committed_len, static_cast<std::int64_t>(live.kv.size()), 4,
      speculative ? 6 : 1);
  expect(cache.available_kv() == 0, "capacity fixture must fill full KV");
  if (swa) expect(cache.available_swa() == 0, "capacity fixture must fill SWA KV");
  const bool fits_partial_page = !speculative && prompt_len == 2;
  expect(needed == (fits_partial_page ? 0 : 4), "next decode exact page requirement");
  expect(cache.check_decode_capacity(needed) == fits_partial_page,
         "capacity gate must admit partial pages and defer a missing page");
  if (pending_verify)
    cache.complete_verify(rows, *pending_verify, {1, 1});
  else
    cache.complete_decode(rows, *pending_decode);
  cache.release(finishing, first_key, false);
  const auto after_collection = qvac_grid::decode_kv_tokens_required(
      live.kv_committed_len, static_cast<std::int64_t>(live.kv.size()), 4,
      speculative ? 6 : 1);
  expect(cache.check_decode_capacity(after_collection),
         "terminal release makes next decode fit after committing pending results");
  const std::vector<std::int64_t> next_lengths{live.kv_committed_len + 1};
  if (speculative)
    (void)cache.prepare_verify({&live}, 3, next_lengths);
  else
    (void)cache.prepare_decode({&live}, next_lengths);
  cache.release(live, second_key, false);
  expect(cache.available_kv() == config.kv_slots, "all full KV returns after release");
  if (swa)
    expect(cache.available_swa() == config.swa_kv_slots, "all SWA KV returns after release");
}

void run_swa_finished_checkpoint() {
  for (const std::int64_t page : {1, 4, 64}) {
    qvac_grid::HybridPrefixCacheConfig config;
    config.page_size = page;
    config.kv_slots = config.swa_kv_slots = 32 * page;
    config.sliding_window_size = 2 * page;
    qvac_grid::HybridPrefixCache cache(config, {});
    qvac_grid::HybridCacheRequest request;
    const auto key = prompt(17, 3 * page + 1);
    cache.match(request, key, 3 * page);
    cache.admit(request);
    (void)cache.prepare_extend({{&request, 0, 3 * page + 1}});
    cache.release(request, key, true);
    // Finished checkpointing transfers the lock to the inserted path before
    // releasing it. This establishes the window boundary even though no live
    // request remains locked; a bare insert skips that lifecycle entirely.
    auto pending = cache.tree()->node_view(cache.tree()->root_id()).children;
    bool has_boundary = false;
    while (!pending.empty()) {
      const auto node = cache.tree()->node_view(pending.back());
      pending.pop_back();
      has_boundary |= node.swa_uuid.has_value();
      expect(node.full_lock_ref == 0 && node.swa_lock_ref == 0,
             "finished SWA checkpoint releases its transferred lock");
      pending.insert(pending.end(), node.children.begin(), node.children.end());
    }
    expect(has_boundary, "finished SWA checkpoint acquired the inserted window lock");
    const auto retained = (3 * page + 1) / page * page;
    expect(cache.available_kv() == config.kv_slots - retained,
           "finished SWA checkpoint retains only page-aligned cached KV");
    qvac_grid::HybridCacheRequest next;
    expect(cache.match(next, key, 3 * page) == 3 * page,
           "finished SWA checkpoint remains reusable");
    cache.not_admitted(next);

    qvac_grid::HybridPrefixCache short_cache(config, {});
    const auto short_key = prompt(18, page + 2);
    qvac_grid::HybridCacheRequest seed;
    short_cache.match(seed, short_key, 0);
    short_cache.admit(seed);
    (void)short_cache.prepare_extend({{&seed, 0, page}});
    short_cache.release(seed, short_key, true);
    qvac_grid::HybridCacheRequest short_request;
    expect(short_cache.match(short_request, short_key, page) == page,
           "short SWA checkpoint regression matches its cached prefix");
    short_cache.admit(short_request);
    (void)short_cache.prepare_extend({{&short_request, page, 2}});
    short_cache.cache_unfinished(short_request, short_key);
    expect(short_request.swa_evicted_seqlen == 0,
           "SWA retirement interval is checked before advancing to the protected prefix");
    short_cache.release(short_request, short_key, false);
  }
}

// EAGLE v2 retains its double buffer even with page-size-one KV. Preparing
// the next verify before collecting the previous one must neither allocate
// from the uncommitted window nor free the next forward's live locations.
void run_unit_page_verify_overlap(bool radix, std::int64_t first_accept) {
  qvac_grid::HybridPrefixCacheConfig config;
  config.kv_slots = 128;
  config.page_size = 1;
  config.decode_alloc_reserve = 8;
  config.mamba_slots = 8;
  config.enable_radix = radix;
  qvac_grid::HybridPrefixCache cache(
      config, qvac_grid::HybridStateOps{[](std::int32_t, std::int32_t) {}, [](std::int32_t) {}});
  qvac_grid::HybridCacheRequest request;
  const auto key = prompt(1, 16);
  cache.match(request, key, 15);
  cache.admit(request);
  (void)cache.prepare_extend({{&request, 0, 16}});
  const auto first = cache.prepare_verify({&request}, 4);
  const auto second = cache.prepare_verify({&request}, 4);
  const auto locations = request.kv;
  expect(locations.size() == 24, "unit-page verify reserves two windows");
  expect(first.seq_lens == second.seq_lens && first.out_cache_loc == second.out_cache_loc,
         "unit-page overlap plans use the committed length");
  cache.complete_verify({&request}, first, {first_accept});
  expect(request.kv == locations, "unit-page collection retains the pending verify locations");
  // The old exact-allocation path shrinks the vector here. Do not exercise
  // its invalid tail iterator after reporting that failed invariant.
  if (request.kv == locations) {
    const auto third = cache.prepare_verify({&request}, 4);
    expect(request.kv.size() == static_cast<std::size_t>(24 + first_accept),
           "unit-page verify replenishes from committed length");
    cache.complete_verify({&request}, second, {4});
    expect(request.kv_committed_len == 20 + first_accept,
           "unit-page overlap ignores stale plan length when committing");
    cache.complete_verify({&request}, third, {1});
  }
  cache.release(request, key, false);
  expect(cache.available_kv() == 128 && cache.available_mamba() == 8,
         "unit-page verify returns all reserved slots at release");
}

// f17f7705a5: a recurrent state cannot be shortened along with the key.
// Speculation or overlap may have tracked beyond the retained output.
void run_finished_checkpoint_overshoot(std::int64_t page, bool previous_checkpoint,
                                      bool verify, std::int64_t retained, bool report) {
  qvac_grid::HybridPrefixCacheConfig config;
  config.kv_slots = 1024;
  config.page_size = page;
  config.decode_alloc_reserve = 12;
  config.track_interval = 64;
  config.mamba_slots = 16;
  config.enable_radix = true;
  qvac_grid::HybridPrefixCache cache(
      config, qvac_grid::HybridStateOps{[](std::int32_t, std::int32_t) {}, [](std::int32_t) {}});
  qvac_grid::HybridCacheRequest request;
  auto key = prompt(1, previous_checkpoint ? 64 : 128);
  cache.match(request, key, static_cast<std::int64_t>(key.size()) - 1);
  cache.admit(request);
  const auto extend = cache.prepare_extend({{&request, 0, static_cast<std::int64_t>(key.size())}});
  const auto older_slot = request.ping_pong[request.last_track];
  if (previous_checkpoint) {
    while (request.kv_committed_len < 128) {
      if (verify) {
        const auto accept = std::min<std::int64_t>(6, 128 - request.kv_committed_len);
        const auto plan = cache.prepare_verify({&request}, 6);
        cache.complete_verify({&request}, plan, {accept});
      } else {
        const auto decode = cache.prepare_decode({&request});
        cache.complete_decode({&request}, decode);
      }
    }
  }
  expect(request.last_track_seqlen == 128, "finish overshoot: latest checkpoint is 128");
  const auto latest_slot = request.ping_pong[request.last_track];
  key = prompt(1, retained);
  cache.release(request, key, true);
  qvac_grid::HybridCacheRequest next;
  const auto matched = cache.match(next, key, static_cast<std::int64_t>(key.size()));
  const auto expected_length = retained >= 128 ? 128 : previous_checkpoint && retained >= 64 ? 64 : 0;
  const auto expected_slot = expected_length == 128 ? std::optional<std::int32_t>(latest_slot)
                           : expected_length == 64 ? std::optional<std::int32_t>(older_slot)
                                                   : std::nullopt;
  expect(matched == expected_length,
         "finish overshoot: use an older named checkpoint or cache nothing");
  expect(next.cow_src == expected_slot,
         "finish overshoot: checkpoint state belongs to the cached key length");
  if (report) {
    const char* kept = !next.cow_src ? "none" : *next.cow_src == latest_slot ? "latest" :
                      previous_checkpoint && *next.cow_src == older_slot ? "previous" : "invalid";
    std::cout << "{\"page\":" << page << ",\"previous\":" << previous_checkpoint
              << ",\"verify\":" << verify << ",\"retained\":" << retained
              << ",\"length\":" << matched << ",\"kept\":\"" << kept << "\"}\n";
  }
  cache.not_admitted(next);
}

void run_checkpoint_cases(bool report) {
  for (const std::int64_t page : {1, 4, 64})
    for (const bool previous : {false, true})
      for (const bool verify : {false, true})
        for (const std::int64_t retained : {32, 96, 128})
          run_finished_checkpoint_overshoot(page, previous, verify, retained, report);
}

void run_swa_retirement_cases(bool report) {
  for (const std::int64_t page : {1, 4, 64, 256})
    for (const std::int64_t window : {4, 13, 128, 200})
      for (const bool shares : {false, true})
        for (const std::int64_t offset : {std::int64_t{0}, std::int64_t{1}, page - 1,
                                         (page - 1 - (window + 512) % page + page) % page}) {
          const auto pre_len = window + 512 + offset;
          qvac_grid::HybridPrefixCacheConfig config;
          config.kv_slots = config.swa_kv_slots = 4096;
          config.page_size = page;
          config.sliding_window_size = window;
          config.enable_radix = shares;
          qvac_grid::HybridPrefixCache cache(config, {});
          qvac_grid::HybridCacheRequest request;
          auto key = prompt(1, pre_len - 1);
          cache.match(request, key, pre_len - 2);
          cache.admit(request);
          (void)cache.prepare_extend({{&request, 0, pre_len - 1}});
          const std::vector<std::int64_t> first{pre_len}, second{pre_len + 1};
          (void)cache.prepare_decode({&request}, first);
          (void)cache.prepare_decode({&request}, second);
          const auto end = request.swa_evicted_seqlen;
          expect(end % page == 0, "SWA retirement remains page aligned");
          const auto mapping = cache.full_to_swa_index_mapping();
          for (std::int64_t i = 0; i < end; ++i)
            expect(mapping[request.kv[i]] == 0, "SWA retired token lost its mapping");
          for (std::int64_t i = end; i < pre_len; ++i)
            expect(mapping[request.kv[i]] != 0, "SWA retained token keeps its mapping");
          if (report)
            std::cout << "{\"page\":" << page << ",\"window\":" << window
                      << ",\"shares\":" << shares << ",\"pre_len\":" << pre_len
                      << ",\"end\":" << end << "}\n";
          cache.release(request, key, false);
          expect(cache.available_kv() == config.kv_slots && cache.available_swa() == config.swa_kv_slots,
                 "SWA retirement and finish free every request-owned slot once");
        }
}

// A chunk's result frees its out-of-window SWA slots although nothing is
// inserted (radix cache off, or a non-cacheable row): the next admission sees
// them, and the next extend reaches the same SWA frontier as without the
// early free. Without SWA the call is a no-op.
void run_unfinished_window_without_insert() {
  for (const std::int64_t page : {1, 4, 256})
    for (const std::int64_t window : {4, 13, 128})
      for (const bool radix : {false, true}) {
        const std::int64_t chunk = 8 * page + 3 * window;
        qvac_grid::HybridPrefixCacheConfig config;
        config.kv_slots = config.swa_kv_slots = (64 * page + 16 * window + page - 1) / page * page;
        config.page_size = page;
        config.sliding_window_size = window;
        config.enable_radix = radix;
        qvac_grid::HybridPrefixCache early(config, {}), late(config, {});
        qvac_grid::HybridCacheRequest a, b;
        const auto key = prompt(3, 3 * chunk);
        for (auto* row : {&a, &b}) {
          (void)(row == &a ? early : late).match(*row, key, 0);
          (row == &a ? early : late).admit(*row);
        }
        (void)early.prepare_extend({{&a, 0, chunk}});
        (void)late.prepare_extend({{&b, 0, chunk}});
        const auto held = config.swa_kv_slots - early.available_swa();
        early.free_unfinished_window(a, static_cast<std::int64_t>(key.size()));
        const auto keep = radix ? (window + page - 1) / page * page : window;
        const auto threshold = std::max<std::int64_t>(0, chunk - 1 - std::max(keep, radix ? page : 0));
        const auto frontier = threshold / page * page;
        const std::string what = "page " + std::to_string(page) + " window " +
                                 std::to_string(window) + (radix ? " radix" : " no radix");
        expect(a.swa_evicted_seqlen == frontier, what + ": the chunk result frees to the window");
        expect(config.swa_kv_slots - early.available_swa() == held - frontier,
               what + ": freed SWA slots are available to the next admission");
        expect(late.available_swa() == config.swa_kv_slots - held && b.swa_evicted_seqlen == 0,
               what + ": without the call the chunk keeps its slots");
        const auto mapping = early.full_to_swa_index_mapping();
        for (std::int64_t i = 0; i < chunk; ++i)
          expect((mapping[a.kv[i]] == 0) == (i < frontier), what + ": SWA mapping follows the frontier");
        (void)early.prepare_extend({{&a, chunk, chunk}});
        (void)late.prepare_extend({{&b, chunk, chunk}});
        if (!radix)
          expect(a.swa_evicted_seqlen == b.swa_evicted_seqlen &&
                     early.available_swa() == late.available_swa(),
                 what + ": the next extend reaches the same frontier");
        early.release(a, key, false);
        late.release(b, key, false);
        expect(early.available_swa() == config.swa_kv_slots &&
                   early.available_kv() == config.kv_slots,
               what + ": release frees every slot once");
      }
  qvac_grid::HybridPrefixCacheConfig config;
  config.kv_slots = 64;
  config.page_size = 4;
  config.enable_radix = false;
  qvac_grid::HybridPrefixCache cache(config, {});
  qvac_grid::HybridCacheRequest request;
  (void)cache.prepare_extend({{&request, 0, 32}});
  const auto available = cache.available_kv();
  cache.free_unfinished_window(request, 32);
  expect(cache.available_kv() == available, "no SWA: free_unfinished_window frees nothing");
  cache.release(request, {}, false);
}

// Identical token prefixes (including a one-token media sentinel) must not
// share KV or recurrent checkpoints across ordered full media identities.
void run_namespaces() {
  for (int layout : {0, 1, 2}) { // FULL, FULL+MAMBA, FULL+SWA
    qvac_grid::HybridPrefixCacheConfig config;
    config.kv_slots = 256;
    config.page_size = 1;
    config.checkpoint_grid = config.track_interval = 4;
    if (layout == 1) config.mamba_slots = 32;
    if (layout == 2) {
      config.sliding_window_size = 16;
      config.swa_kv_slots = 256;
    }
    qvac_grid::HybridPrefixCache cache(config, {
        [](std::int32_t, std::int32_t) {}, [](std::int32_t) {}});
    const std::vector<std::int64_t> key{1, 1000000, 3, 4, 5, 6, 7, 8, 9};
    auto prefill = [&](qvac_grid::HybridCacheRequest& request, std::int64_t prefix) {
      cache.admit(request);
      (void)cache.prepare_extend({{&request, prefix, 8 - prefix}});
      cache.cache_unfinished(request, key);
    };
    qvac_grid::HybridCacheRequest first;
    first.extra_key = "ordered-media-A";
    expect(cache.match(first, key, 8) == 0, "first namespace starts cold");
    prefill(first, 0);
    const auto first_kv = first.kv;
    cache.release(first, key, true);
    expect(first.extra_key == "ordered-media-A", "finish retains request namespace");

    qvac_grid::HybridCacheRequest other;
    other.extra_key = "ordered-media-B";
    expect(cache.match(other, key, 8) == 0, "different media cannot reuse identical tokens");
    prefill(other, 0);
    expect(other.kv != first_kv, "different media receive distinct KV");
    cache.release(other, key, true);
    qvac_grid::HybridCacheRequest text;
    expect(cache.match(text, key, 8) == 0, "text namespace cannot reuse media KV");
    cache.not_admitted(text);

    expect(cache.match(first, key, 8) == 8, "same media reuses unfinished/finished checkpoint");
    expect(first.kv == first_kv, "same media recovers its original KV");
    prefill(first, 8);
    cache.release(first, key, false); // retract and readmit
    expect(first.extra_key == "ordered-media-A", "retraction retains request namespace");
    expect(cache.match(first, key, 8) == 8, "readmission matches its own namespace");
    cache.not_admitted(first);
    expect(cache.reset(), "unlocked namespace cache resets");
    expect(cache.match(other, key, 8) == 0, "flush clears every namespace");
    cache.not_admitted(other);
  }
}

void run_spec_allocation(std::int64_t page, bool swa) {
  using namespace qvac_grid;
  HybridPrefixCacheConfig config;
  config.kv_slots = 256; config.page_size = page;
  config.mamba_slots = swa ? 0 : 8;
  config.enable_radix = false; config.decode_alloc_reserve = 8;
  if (swa) { config.sliding_window_size = 16; config.swa_kv_slots = 256; }
  HybridStateOps ops{[](auto, auto) {}, [](auto) {}};
  HybridPrefixCache cache(config, ops), reference(config, ops);
  std::vector<HybridCacheRequest> state(2), expected(2);
  std::vector<HybridCacheRequest*> rows{&state[0], &state[1]}, refs{&expected[0], &expected[1]};
  const std::vector<std::int64_t> prompt_lens{5, 9};
  for (auto pair : {std::pair{&cache, &rows}, std::pair{&reference, &refs}}) {
    std::vector<HybridExtendRow> extend;
    for (std::size_t i = 0; i < 2; ++i) {
      pair.first->match(*(*pair.second)[i], {}, 0);
      pair.first->admit(*(*pair.second)[i]);
      extend.push_back({(*pair.second)[i], 0, prompt_lens[i]});
    }
    (void)pair.first->prepare_extend(extend);
  }
  for (int round = 0; round < 3; ++round) {
    std::vector<std::int64_t> allocated, committed;
    for (auto* row : rows) {
      allocated.push_back(row->kv.size()); committed.push_back(row->kv_committed_len);
    }
    const auto plan = page_aligned_decode_alloc_lens(allocated, committed, 8, page);
    cache.alloc_for_spec_decode(rows, plan.cur_kv_lens, plan.nxt_kv_lens);
    (void)reference.prepare_verify(refs, 4, committed);
    for (std::size_t i = 0; i < 2; ++i) {
      expect(state[i].kv == expected[i].kv, "spec reservation preserves shared allocator order");
      expect(state[i].kv_committed_len == committed[i] && state[i].decode_batch_idx == 0 &&
          !state[i].last_track_seqlen, "allocation alone changes no commit/counter/checkpoint");
      state[i].kv_committed_len += i + 1; expected[i].kv_committed_len += i + 1;
    }
    const auto available = cache.available_kv();
    cache.alloc_for_spec_decode(rows, plan.nxt_kv_lens, plan.nxt_kv_lens);
    expect(cache.available_kv() == available, "zero-demand reservation allocates nothing");
    bool rejected = false;
    try { cache.alloc_for_spec_decode(rows, {0, 0}, plan.nxt_kv_lens); }
    catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected && cache.available_kv() == available, "stale bounds reject before allocation");
  }
  cache.alloc_for_spec_decode({}, {}, {});
  for (auto& row : state) cache.release(row, {}, false);
  for (auto& row : expected) reference.release(row, {}, false);
  expect(cache.available_kv() == config.kv_slots && cache.available_mamba() == config.mamba_slots,
      "release returns prompt and speculative headroom");
  if (swa) expect(cache.available_swa() == config.swa_kv_slots, "release returns SWA headroom");
}

void run_deferred_mamba_release() {
  qvac_grid::HybridPrefixCacheConfig config;
  config.kv_slots = 16;
  config.mamba_slots = 1;
  config.enable_radix = false;
  qvac_grid::HybridPrefixCache cache(config, {[](std::int32_t, std::int32_t) {},
                                             [](std::int32_t) {}});
  qvac_grid::HybridCacheRequest first;
  (void)cache.prepare_extend({{&first, 0, 1}});
  const auto working = first.mamba;
  const auto retained = cache.release(first, {}, false, /*retain_working_slot=*/true);
  expect(retained == working && first.mamba < 0 && cache.available_mamba() == 0 &&
             cache.available_kv() == config.kv_slots,
         "cache release returns KV but keeps a working slot owned by the runner");
  if (!retained) return;
  cache.release_mamba_slot(*retained);
  qvac_grid::HybridCacheRequest second;
  (void)cache.prepare_extend({{&second, 0, 1}});
  expect(second.mamba == working, "the next request can reuse the disowned working slot");
  cache.release(second, {}, false);
}

}  // namespace

// split_cached_prefix_by_tier, with expected values from SGLang's function.
void run_tier_split() {
  struct Case {
    std::int64_t prefix, host, storage;
    std::optional<std::int64_t> start;
    bool host_is_storage;
    std::int64_t device_out, host_out, storage_out;
  };
  const Case cases[] = {{10, 4, 0, {}, false, 6, 4, 0},  {10, 6, 4, {}, false, 4, 2, 4},
                        {10, 6, 8, 2, false, 2, 0, 8},   {8, 6, 8, 2, false, 2, 0, 6},
                        {10, 6, 0, {}, true, 4, 0, 6},   {12, 8, 4, 6, false, 4, 4, 4},
                        {3, 8, 4, {}, false, 0, 0, 3}};
  for (const auto& c : cases) {
    const auto tiers = qvac_grid::split_cached_prefix_by_tier(c.prefix, c.host, c.storage, c.start,
                                                              c.host_is_storage);
    expect(tiers.device == c.device_out && tiers.host == c.host_out &&
               tiers.storage == c.storage_out,
           "tier split prefix=" + std::to_string(c.prefix) + " host=" + std::to_string(c.host) +
               " storage=" + std::to_string(c.storage));
  }
  qvac_grid::Req req;
  req.host_hit_length = 8;
  req.host_loaded_length = 5;
  req.storage_hit_length = 4;
  expect(req.materialized_host_hit_len() == 5, "materialized host hit");
  expect(req.fulfilled_storage_hit_len(3) == 3, "fulfilled storage hit without a start");
  req.storage_hit_start = 6;
  expect(req.fulfilled_storage_hit_len(8) == 2 && req.fulfilled_storage_hit_len(4) == 0,
         "fulfilled storage hit with a start");
}

int main(int argc, char** argv) {
  run_tier_split();
  run_deferred_mamba_release();
  for (auto page : {1, 4})
    for (bool swa : {false, true}) run_spec_allocation(page, swa);
  run_namespaces();
  if (argc == 2 && std::string(argv[1]) == "--swa-retirement") {
    run_swa_retirement_cases(true);
    return failures != 0;
  }
  run_swa_retirement_cases(false);
  if (argc == 2 && std::string(argv[1]) == "--checkpoint-cases") {
    run_checkpoint_cases(true);
    return failures != 0;
  }
  run_checkpoint_cases(false);
  for (bool radix : {false, true})
    for (std::int64_t accepted : {1, 4})
      run_unit_page_verify_overlap(radix, accepted);
  for (bool swa : {false, true}) {
    run_overlap_capacity(swa, false, 2);
    run_overlap_capacity(swa, false, 3);
    run_overlap_capacity(swa, true, 2);
  }
  run_swa(true);
  run_swa(false);
  run_swa_finished_checkpoint();
  run_unfinished_window_without_insert();
  for (int reject_at : {0, 2}) {
    run_swa(true, reject_at);
    run_swa(false, reject_at);
  }
  {
    // Without SWA the mapping accessors are empty.
    qvac_grid::HybridPrefixCacheConfig config;
    config.kv_slots = 64 * 64;
    config.page_size = 64;
    config.mamba_slots = 8;
    qvac_grid::HybridPrefixCache cache(
        config, qvac_grid::HybridStateOps{[](std::int32_t, std::int32_t) {}, [](std::int32_t) {}});
    const auto update = cache.take_mapping_update();
    expect(cache.full_to_swa_index_mapping().empty() && !update.reset &&
               update.pages.empty() && cache.swa_allocator() == nullptr,
           "no SWA: empty mapping accessors");
  }
  // Without the radix cache: 8 requests on 8 slots (ratio 1).
  run(false, 8, 8);
  // With it: the working slot and the ping-pong pair, 3 per request.
  run(true, 4, 12);
  if (failures != 0) return 1;
  std::cout << "component=hybrid_prefix_cache\nstatus=pass\n";
  return 0;
}
