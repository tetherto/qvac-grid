#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace qvac_grid {

// --mamba-radix-cache-strategy after resolution.
enum class MambaCacheStrategy : std::uint8_t {
  NoBuffer = 0,
  ExtraBuffer = 1,
  ExtraBufferLazy = 2,
};

// What the model contributes to the resolution: whether its architecture
// supports the extra buffer, and the page size its model override forces.
struct MambaRadixCacheModel {
  bool supports_extra_buffer = false;
  std::int64_t page_size = 1;  // resolved; 0 or 1 means unpaged
};

struct MambaRadixCacheRequest {
  // --mamba-radix-cache-strategy (empty means auto); the older
  // --mamba-scheduler-strategy spelling is folded in by the caller.
  std::string_view strategy;
  bool disable_radix_cache = false;
  bool disable_overlap_schedule = false;
  std::string_view linear_attn_backend;  // --linear-attn-backend (empty: triton)
  MambaRadixCacheModel model;
};

struct MambaRadixCacheResolution {
  // False when the radix cache is off.
  bool uses_mamba_radix_cache = false;
  MambaCacheStrategy strategy = MambaCacheStrategy::NoBuffer;
  // auto's no_buffer arm also turns overlap scheduling off.
  bool disable_overlap_schedule = false;
  [[nodiscard]] bool extra_buffer() const noexcept {
    return strategy != MambaCacheStrategy::NoBuffer;
  }
  [[nodiscard]] std::string_view strategy_name() const noexcept;
};

// The one spelling of the strategy flag: --mamba-radix-cache-strategy, or
// the older --mamba-scheduler-strategy when only it is set. Rejects two
// different values.
[[nodiscard]] std::string requested_mamba_radix_cache_strategy(
    std::string_view radix_cache_strategy, std::string_view scheduler_strategy);

// Resolves the strategy, then validates the extra-buffer or no-buffer choice.
// Idempotent: a resolved strategy resolves to itself. Throws
// std::invalid_argument for an unsupported extra buffer, a paged or
// overlap-scheduled no_buffer, and extra_buffer_lazy, which is not
// implemented.
[[nodiscard]] MambaRadixCacheResolution resolve_mamba_radix_cache(
    const MambaRadixCacheRequest& request);

// mamba_extra_buffer_of over resolved server arguments: the strategy a
// model's pools and the scheduler run. resolve_server_args resolves auto
// first; an unresolved auto with the radix cache on is a logic error.
[[nodiscard]] MambaCacheStrategy resolved_mamba_cache_strategy(
    std::string_view radix_cache_strategy, std::string_view scheduler_strategy,
    bool disable_radix_cache);

// The ping-pong tracking slots a request holds initially.
[[nodiscard]] constexpr std::int64_t mamba_tracking_slots(
    bool extra_buffer, bool overlap, bool lazy = false) noexcept {
  if (!extra_buffer) return 0;
  if (lazy) return 1;
  return overlap ? 2 : 1;
}

}  // namespace qvac_grid
