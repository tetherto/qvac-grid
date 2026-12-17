#pragma once

// KV allocation demand. Counts name the allocation, not its shortfall; window
// names are storage declarations.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {

struct KVDemand {
  std::int64_t full_tokens = 0;
  std::map<std::string, std::int64_t> window_tokens;
  std::int64_t state_slots = 0;
  std::int64_t request_rows = 0;

  [[nodiscard]] static KVDemand same_tokens(
      std::span<const std::string> names, std::int64_t tokens,
      std::int64_t states = 0) {
    KVDemand demand{.full_tokens = tokens, .state_slots = states};
    for (const auto& name : names) demand.window_tokens.emplace(name, tokens);
    return demand;
  }

  const KVDemand& checked(std::span<const std::string> names) const {
    if (full_tokens < 0 || state_slots < 0 || request_rows < 0)
      throw std::invalid_argument("negative KV demand");
    if (window_tokens.size() != names.size())
      throw std::invalid_argument("a demand must name every window pool");
    for (const auto& name : names) {
      const auto it = window_tokens.find(name);
      if (it == window_tokens.end())
        throw std::invalid_argument("demand is missing window pool " + name);
      if (it->second < 0)
        throw std::invalid_argument("negative demand for window pool " + name);
    }
    return *this;
  }

  [[nodiscard]] KVDemand completed(std::span<const std::string> names) const {
    KVDemand result = *this;
    for (const auto& [name, count] : window_tokens)
      if (std::find(names.begin(), names.end(), name) == names.end())
        throw std::invalid_argument("no window pool " + name);
    for (const auto& name : names) result.window_tokens.try_emplace(name, 0);
    result.checked(names);
    return result;
  }

  [[nodiscard]] bool is_empty() const noexcept {
    return full_tokens <= 0 && state_slots <= 0 && request_rows <= 0 &&
        std::none_of(window_tokens.begin(), window_tokens.end(),
                     [](const auto& entry) { return entry.second > 0; });
  }
};

namespace kv_demand_detail {
inline std::int64_t count(__int128 value) {
  if (value < 0 || value > std::numeric_limits<std::int64_t>::max())
    throw std::overflow_error("KV demand exceeds int64");
  return static_cast<std::int64_t>(value);
}
inline std::int64_t ceil_align(std::int64_t value, std::int64_t page) {
  if (value < 0 || page <= 0) throw std::invalid_argument("invalid KV demand alignment");
  return count((static_cast<__int128>(value) + page - 1) / page * page);
}
}  // namespace kv_demand_detail

inline std::int64_t retained_window_tokens(std::int64_t window, std::int64_t page,
                                         bool shares_prefixes = true) {
  return shares_prefixes ? kv_demand_detail::ceil_align(std::max(window, page), page) : window;
}

struct RequestDemandInputs {
  std::int64_t input_tokens = 0;
  std::int64_t max_new_tokens = 0;
  std::map<std::string, std::optional<std::int64_t>> windows;
  std::int64_t page_size = 1;
  std::int64_t prefill_retire_lag = 0;
  std::int64_t eviction_interval = 1;
  std::int64_t checkpoint_interval = 0;
  std::int64_t decode_retire_lag = 0;
  std::optional<std::int64_t> chunk_size;
  std::int64_t state_slots = 0;
  std::int64_t request_rows = 0;
  std::map<std::string, std::int64_t> host_hit_lengths;
  std::int64_t extra_tokens = 0;
  std::int64_t cached_tokens = 0;
};

inline KVDemand request_demand(const RequestDemandInputs& x) {
  using kv_demand_detail::count;
  using kv_demand_detail::ceil_align;
  if (x.input_tokens < 0 || x.max_new_tokens < 0 || x.page_size <= 0 ||
      x.prefill_retire_lag < 0 || x.decode_retire_lag < 0 ||
      x.eviction_interval < 1 || x.checkpoint_interval < 0 ||
      (x.chunk_size && *x.chunk_size < 0) || x.state_slots < 0 ||
      x.request_rows < 0 || x.extra_tokens < 0 || x.cached_tokens < 0)
    throw std::invalid_argument("invalid request demand inputs");
  const bool decodes = x.max_new_tokens > 0;
  const auto retention = decodes ? std::max(x.eviction_interval, x.checkpoint_interval) : 0;
  const auto ahead = decodes ? x.decode_retire_lag : 0;
  const auto rows = static_cast<__int128>(x.input_tokens) + x.max_new_tokens;
  const auto last_chunk = x.chunk_size ? std::min(x.input_tokens, *x.chunk_size) : x.input_tokens;
  KVDemand demand{
      .full_tokens = count(static_cast<__int128>(ceil_align(x.input_tokens, x.page_size)) +
                          x.max_new_tokens + std::max<std::int64_t>(0, ahead - 1) +
                          x.page_size + x.extra_tokens),
      .state_slots = x.state_slots, .request_rows = x.request_rows};
  for (const auto& [name, window] : x.windows) {
    const auto hit = x.host_hit_lengths.find(name);
    const auto hit_pages = hit != x.host_hit_lengths.end() && hit->second > 0
        ? ceil_align(hit->second, x.page_size) : 0;
    __int128 held = rows + ahead;
    if (window && *window > 0) {
      const auto retained = retained_window_tokens(*window, x.page_size);
      const auto in_prefix = std::min(retained, x.cached_tokens);
      const auto tail = std::max(x.checkpoint_interval - 1, last_chunk);
      const auto beside = std::max<__int128>(
          static_cast<__int128>(x.prefill_retire_lag) + last_chunk + tail, retention - 1);
      held = std::min(held, retained + beside + ahead - in_prefix);
    }
    demand.window_tokens.emplace(name, count(held + x.page_size + hit_pages));
  }
  return demand;
}

inline std::int64_t chunk_granule(std::int64_t page,
                                std::optional<std::int64_t> align = {}) {
  if (page <= 0 || (align && *align < 0))
    throw std::invalid_argument("invalid chunk alignment");
  return !align || *align == 0 ? page : kv_demand_detail::count(
      static_cast<__int128>(page / std::gcd(page, *align)) * *align);
}

inline std::optional<std::int64_t> smallest_admissible_chunk(
    std::optional<std::int64_t> chunk, std::int64_t page,
    std::optional<std::int64_t> align = {}) {
  if (!chunk) return {};
  const auto granule = chunk_granule(page, align);
  return *chunk >= granule ? granule : 0;
}

inline std::int64_t largest_fitting_chunk(const std::function<bool(std::int64_t)>& fits,
                                        std::int64_t limit, std::int64_t granule) {
  if (granule <= 0) throw std::invalid_argument("chunk granule must be positive");
  std::int64_t low = 0, high = std::max<std::int64_t>(0, limit) / granule;
  while (low < high) {
    const auto distance = high - low;
    const auto mid = low + distance / 2 + distance % 2;
    if (fits(mid * granule)) low = mid;
    else high = mid - 1;
  }
  return low * granule;
}

}  // namespace qvac_grid
