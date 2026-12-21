#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace qvac_grid {
// Eager prefill sees scheduler counts shared by every expert owner.
// Captured graphs use only the row geometry fixed at capture time.
inline bool use_tensor_parallel_experts(std::int64_t rows, std::int64_t tp_limit,
                                        std::span<const std::int64_t> eager_prefill_rows = {}) {
  return rows <= tp_limit ||
         std::count_if(eager_prefill_rows.begin(), eager_prefill_rows.end(),
                       [](std::int64_t count) { return count > 0; }) == 1;
}

// Moving a layer's experts to the other layout exchanges its packed weights
// between every rank, and the next captured step moves them back. An eager
// prefill therefore keeps the loaded layout until the prefill rows since the
// last captured step reach `switch_rows`; zero moves on every preference.
// Every rank sees the same gathered counts and the same replays, so every
// rank chooses alike.
class ExpertLayoutPrefillPolicy {
 public:
  explicit ExpertLayoutPrefillPolicy(std::int64_t switch_rows) : switch_rows_(switch_rows) {
    if (switch_rows < 0) throw std::invalid_argument("expert layout switch rows must be nonnegative");
  }
  // One eager prefill forward: the rows gathered over every rank.
  void add_prefill(std::int64_t gathered_rows) noexcept {
    if (gathered_rows > 0) streak_.fetch_add(gathered_rows, std::memory_order_relaxed);
  }
  // A captured step selects its own layout.
  void end_streak() noexcept { streak_.store(0, std::memory_order_relaxed); }
  [[nodiscard]] bool use_tensor_parallel(bool preferred, bool loaded) const noexcept {
    return preferred == loaded || streak_.load(std::memory_order_relaxed) >= switch_rows_
        ? preferred : loaded;
  }
 private:
  std::int64_t switch_rows_;
  std::atomic<std::int64_t> streak_{0};
};
}  // namespace qvac_grid
