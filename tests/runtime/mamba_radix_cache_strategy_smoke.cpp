// The shared --mamba-radix-cache-strategy resolution and validation,
// mamba_tracking_slots, and the hybrid prefix cache's one tracking slot
// without overlap scheduling.
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/mem_cache/mamba_radix_cache_strategy.h"

using namespace qvac_grid;

namespace {
void require(bool ok, const std::string& why) {
  if (!ok) throw std::runtime_error(why);
}
template <class F>
void rejects(F f, const std::string& message) {
  try {
    f();
  } catch (const std::exception& error) {
    require(std::string(error.what()).find(message) != std::string::npos,
            "rejection must name " + message + ": " + error.what());
    return;
  }
  throw std::runtime_error("accepted: " + message);
}

MambaRadixCacheResolution resolve(std::string_view strategy, bool disable_overlap,
                                  std::int64_t page_size, std::string_view backend = {},
                                  bool supports = true, bool disable_radix = false) {
  return resolve_mamba_radix_cache({.strategy = strategy,
                                    .disable_radix_cache = disable_radix,
                                    .disable_overlap_schedule = disable_overlap,
                                    .linear_attn_backend = backend,
                                    .model = {.supports_extra_buffer = supports,
                                              .page_size = page_size}});
}

void resolution() {
  // auto: extra_buffer with overlap or paging, else no_buffer and overlap off.
  auto r = resolve("auto", false, 1);
  require(r.uses_mamba_radix_cache && r.strategy == MambaCacheStrategy::ExtraBuffer &&
              !r.disable_overlap_schedule, "auto, overlap, page 1");
  r = resolve("", true, 1);
  require(r.strategy == MambaCacheStrategy::NoBuffer && r.disable_overlap_schedule,
          "auto, no overlap, page 1");
  r = resolve("auto", true, 64);
  require(r.strategy == MambaCacheStrategy::ExtraBuffer && r.disable_overlap_schedule,
          "auto, no overlap, page 64");
  r = resolve("auto", false, 1, "flashinfer");
  require(r.strategy == MambaCacheStrategy::NoBuffer && r.disable_overlap_schedule,
          "auto without the triton backend forces no_buffer and overlap off");
  r = resolve("auto", false, 1, {}, false);
  require(r.strategy == MambaCacheStrategy::NoBuffer && r.disable_overlap_schedule,
          "auto for an architecture without extra_buffer support");
  require(resolve("extra_buffer", true, 1).strategy == MambaCacheStrategy::ExtraBuffer,
          "explicit extra_buffer without overlap");
  // Resolving a resolved value is a no-op.
  require(resolve(resolve("auto", false, 1).strategy_name(), false, 1).strategy ==
              MambaCacheStrategy::ExtraBuffer, "idempotent");
  // The radix cache off: nothing resolved, nothing validated.
  r = resolve("no_buffer", false, 64, {}, true, true);
  require(!r.uses_mamba_radix_cache && r.strategy == MambaCacheStrategy::NoBuffer &&
              !r.disable_overlap_schedule, "radix cache off");
  rejects([] { (void)resolve("no_buffer", true, 64); }, "page size 1");
  rejects([] { (void)resolve("no_buffer", false, 1); }, "--disable-overlap-schedule");
  rejects([] { (void)resolve("extra_buffer", false, 1, "flashinfer"); }, "use no_buffer");
  rejects([] { (void)resolve("extra_buffer_lazy", false, 1); }, "not implemented");
  rejects([] { (void)resolve("fast", false, 1); }, "not one of");
  // The older flag spelling folds into the strategy.
  require(requested_mamba_radix_cache_strategy("", "no_buffer") == "no_buffer" &&
              requested_mamba_radix_cache_strategy("", "") == "auto" &&
              requested_mamba_radix_cache_strategy("auto", "extra_buffer") == "extra_buffer" &&
              requested_mamba_radix_cache_strategy("no_buffer", "auto") == "no_buffer" &&
              requested_mamba_radix_cache_strategy("extra_buffer", "extra_buffer") == "extra_buffer",
          "flag spellings");
  rejects([] { (void)requested_mamba_radix_cache_strategy("extra_buffer", "no_buffer"); },
          "conflicts");
  // mamba_extra_buffer_of over resolved arguments.
  require(resolved_mamba_cache_strategy("extra_buffer", "", false) == MambaCacheStrategy::ExtraBuffer &&
              resolved_mamba_cache_strategy("", "no_buffer", false) == MambaCacheStrategy::NoBuffer &&
              resolved_mamba_cache_strategy("auto", "", true) == MambaCacheStrategy::NoBuffer,
          "resolved strategy");
  rejects([] { (void)resolved_mamba_cache_strategy("auto", "", false); }, "unresolved");
  // get_mamba_tracking_slots.
  static_assert(mamba_tracking_slots(true, true) == 2 && mamba_tracking_slots(true, false) == 1 &&
                mamba_tracking_slots(true, true, true) == 1 && mamba_tracking_slots(false, true) == 0);
}

// One request: a 128-token prefill (two 64-token grids), decode across the
// 256-token track interval, then finish; slots must balance either way.
void tracking(std::int64_t slots) {
  HybridPrefixCacheConfig config;
  config.kv_slots = 1024;
  config.mamba_slots = 8;
  config.mamba_track_slots = slots;
  std::vector<int> state(9, -1);
  HybridPrefixCache cache(config, {[&](int src, int dst) { state[dst] = state[src]; },
                                   [&](int slot) { state[slot] = 0; }});
  require(cache.tracks_checkpoints(), "extra_buffer tracks checkpoints");
  std::vector<std::int64_t> key(255, 3);
  HybridCacheRequest req;
  cache.match(req, key, 0);
  cache.admit(req);
  const auto plan = cache.prepare_extend({{&req, 0, 255}});
  require(cache.available_mamba() == 8 - 1 - slots,
          std::to_string(slots) + " tracking slot(s) allocated");
  require((slots == 1) == (req.ping_pong[1] < 0), "second slot only with overlap");
  require(plan.track_seqlens[0] == 255 && req.last_track_seqlen == 192, "prefill tracked");
  require(req.next_track == (slots == 2 ? 1 : 0) && req.last_track == 0,
          "get_mamba_ping_pong_other_idx");
  for (std::int64_t step = 0; step < 2; ++step) {
    auto decode = cache.prepare_decode({&req});
    require(decode.track_slots[0] == req.ping_pong[static_cast<std::size_t>(req.next_track)],
            "decode tracks into the next slot");
    cache.complete_decode({&req}, decode);
  }
  require(req.next_track == 0 || slots == 2, "one slot never flips");
  key.push_back(4);
  cache.release(req, key, true);
  // The finished checkpoint stays in the tree; every other slot is free.
  require(cache.available_mamba() == 7, "tracking slots balance");
  require(cache.reset() && cache.available_mamba() == 8, "reset");
  std::cout << "{\"track_slots\":" << slots << ",\"ok\":true}\n";
}
}  // namespace

int main() {
  try {
    resolution();
    tracking(2);
    tracking(1);
    rejects([] {
      HybridPrefixCacheConfig config;
      config.kv_slots = 64;
      config.mamba_slots = 4;
      config.mamba_track_slots = 3;
      HybridPrefixCache cache(config, {[](int, int) {}, [](int) {}});
    }, "tracking slots");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
