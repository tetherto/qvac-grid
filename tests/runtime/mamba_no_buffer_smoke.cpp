#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"

void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
int main() {
  // Checkpoint level 3 checkpoints every chunk; level 2 (the default) defers a
  // running request's checkpoint unless it reached its branching point.
  // `branching` puts the branching point at the checkpoint length; otherwise
  // the request has none.
  for (int level : {3, 2}) {
    for (bool branching : {false, true}) {
      for (bool finished : {false, true}) {
        for (int length : {1, 63, 64, 65, 129}) {
          const bool deferred = level < 3 && !finished && !branching;
          qvac_grid::HybridPrefixCacheConfig config;
          config.kv_slots = 512;
          config.mamba_slots = 8;
          config.enable_mamba_extra_buffer = false;
          config.hybrid_cache_checkpoints_level = level;
          std::vector<int> state(9, -1);
          int copies = 0;
          qvac_grid::HybridPrefixCache cache(config, {
              [&](int src, int dst) { state[dst] = state[src]; ++copies; },
              [&](int slot) { state[slot] = 0; }});
          std::vector<std::int64_t> key(length, 7);
          qvac_grid::HybridCacheRequest req;
          cache.match(req, key, 0);
          cache.admit(req);
          auto plan = cache.prepare_extend({{&req, 0, length}});
          require(req.ping_pong[0] == -1 && !cache.tracks_checkpoints(), "no track buffers");
          require(plan.track_seqlens[0] == -1, "no prefill tracking");
          state[req.mamba] = length;
          req.branching_seqlen.reset();
          if (branching) req.branching_seqlen = length;
          if (finished) cache.release(req, key, true);
          else cache.cache_unfinished(req, key);
          auto hit = const_cast<qvac_grid::UnifiedRadixCache*>(cache.tree())->match_prefix(key);
          require(hit.mamba_value.has_value() != deferred,
                  deferred ? "deferred state checkpoint published" : "missing state checkpoint");
          std::cout << "{\"level\":" << level << ",\"branching\":" << branching
                    << ",\"finished\":" << finished << ",\"length\":" << length
                    << ",\"cached\":" << hit.device_indices.size() << ",\"state\":"
                    << (hit.mamba_value ? std::to_string(state[*hit.mamba_value]) : "null")
                    << ",\"copies\":" << copies
                    << ",\"free\":" << cache.available_mamba() << "}\n";
          if (deferred) {
            // The running request keeps its live state and KV; finishing
            // publishes them.
            require(hit.device_indices.empty(), "deferred checkpoint cached KV");
            cache.release(req, key, true);
          } else if (!finished) {
            // The copied checkpoint must survive subsequent mutation of live state.
            state[req.mamba] = -100;
            require(state[*hit.mamba_value] == length, "live state aliases checkpoint");
            cache.release(req, key, false);
          }
          require(cache.available_mamba() == 7, "checkpoint ownership lost");
          // A cold duplicate returns its unused state; the existing state is retained.
          qvac_grid::HybridCacheRequest duplicate;
          cache.match(duplicate, key, 0);
          cache.admit(duplicate);
          (void)cache.prepare_extend({{&duplicate, 0, length}});
          if (!finished) cache.cache_unfinished(duplicate, key);
          cache.release(duplicate, key, true);
          require(cache.available_mamba() == 7, "duplicate leaked state");
          qvac_grid::HybridCacheRequest warm;
          require(cache.match(warm, key, length) == length, "no-buffer prefix hit");
          cache.admit(warm);
          (void)cache.prepare_extend({{&warm, length, 0}});
          require(state[warm.mamba] == length, "copy-on-write lost checkpoint");
          auto decode = cache.prepare_decode({&warm});
          require(!decode.track_mask[0], "no-buffer decode tracks state");
          cache.complete_decode({&warm}, decode);
          state[warm.mamba] = length + 1;
          key.push_back(8);
          cache.release(warm, key, true);
          require(cache.reset() && cache.available_mamba() == 8 && cache.available_kv() == 512,
                  "reset leaked slots");
        }
      }
    }
  }
}
