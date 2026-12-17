#pragma once

#include "qvac_grid/managers/load_snapshot.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>

namespace qvac_grid {
// Launch metadata for record_step_counters, kept with the pending result:
// overlap may launch another batch before completing it.
struct StepCounterBatch {
  std::uint64_t forward_iter = 0;
  double launch_ts = 0.;
  bool is_prefill = false, after_idle_gap = false, health_check = false;
  std::int64_t extend_num_tokens = 0, batch_size = 0;
};

class SchedulerStepCounters {
public:
  void record_step_counters(const StepCounterBatch& batch, double end_ts,
                            std::int64_t generated) {
    if (batch.health_check || batch.batch_size == 0) return;
    const auto prev = prev_step_;
    prev_step_ = batch;
    const bool contiguous = prev && !batch.after_idle_gap &&
        prev->forward_iter + 1 == batch.forward_iter && prev->is_prefill == batch.is_prefill;
    double start_ts = batch.launch_ts;
    std::int64_t step_us;
    if (batch.is_prefill) {
      const auto prev_end = prev_prefill_end_ts_;
      prev_prefill_end_ts_ = end_ts;
      if (prev_end) start_ts = contiguous ? *prev_end : std::max(start_ts, *prev_end);
      double paused = 0.;
      for (const auto& [begin, end] : pause_intervals_)
        paused += std::max(0., std::min(end_ts, end) - std::max(start_ts, begin));
      if (pause_started_at_)
        paused += std::max(0., end_ts - std::max(start_ts, *pause_started_at_));
      step_us = static_cast<std::int64_t>((end_ts - start_ts - paused) * 1e6);
      while (!pause_intervals_.empty() && pause_intervals_.front().second <= end_ts)
        pause_intervals_.pop_front();
    } else {
      if (!contiguous) return;
      step_us = static_cast<std::int64_t>((batch.launch_ts - prev->launch_ts) * 1e6);
    }
    if (step_us <= 0 || (!batch.is_prefill && step_us >= 2000000)) return;
    if (batch.is_prefill) {
      total_prefill_busy_us += step_us;
      total_prefill_uncached_tokens += batch.extend_num_tokens;
    } else if (batch.batch_size > 0) {
      const double b = static_cast<double>(batch.batch_size), t = static_cast<double>(step_us);
      decode_moment_totals[0] += 1.;
      decode_moment_totals[1] += b;
      decode_moment_totals[2] += t;
      decode_moment_totals[3] += b * b;
      decode_moment_totals[4] += b * t;
      decode_moment_totals[5] += static_cast<double>(generated);
    }
  }
  void pause(double now) { pause_started_at_ = now; }
  void resume(double now) {
    if (pause_started_at_) pause_intervals_.emplace_back(*pause_started_at_, now);
    pause_started_at_.reset();
  }
  void update_load(LoadSnapshot& load) const {
    load.total_prefill_uncached_tokens = total_prefill_uncached_tokens;
    load.total_prefill_busy_us = total_prefill_busy_us;
    if (decode_moment_totals[0] > 0) {
      json::Value::Array moments;
      for (const auto value : decode_moment_totals) moments.emplace_back(value);
      load.decode_moments = json::Value(std::move(moments));
    }
  }
  std::int64_t total_prefill_uncached_tokens = 0, total_prefill_busy_us = 0;
  std::array<double, 6> decode_moment_totals{};
private:
  std::optional<StepCounterBatch> prev_step_;
  std::optional<double> prev_prefill_end_ts_, pause_started_at_;
  std::deque<std::pair<double, double>> pause_intervals_;
};
} // namespace qvac_grid
