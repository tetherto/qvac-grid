#pragma once

#include "qvac_grid/managers/load_snapshot.h"
#include "qvac_grid/observability/metric_buckets.h"
#include <deque>
#include <tuple>
#include <algorithm>
#include <optional>
#include <map>
#include <limits>

namespace qvac_grid {
// Host observations never wait for the model stream. Reprocessed prefill is
// charged to work, but excluded from the first-attempt cache hit rate and
// effective-token counters.
class CacheHitRateWindow {
public:
  double add(std::int64_t hit_tokens, std::int64_t total_tokens, double now) {
    if (total_tokens > 0) {
      samples_.emplace_back(now, hit_tokens, total_tokens);
      hit_tokens_ += hit_tokens;
      total_tokens_ += total_tokens;
    }
    while (!samples_.empty() && std::get<0>(samples_.front()) <= now - 15.) {
      hit_tokens_ -= std::get<1>(samples_.front());
      total_tokens_ -= std::get<2>(samples_.front());
      samples_.pop_front();
    }
    return total_tokens_ > 0 ? static_cast<double>(hit_tokens_) / total_tokens_ : 0.;
  }
private:
  std::deque<std::tuple<double, std::int64_t, std::int64_t>> samples_;
  std::int64_t hit_tokens_ = 0, total_tokens_ = 0;
};

struct PrefillStats {
  std::int64_t log_input_tokens = 0, log_hit_tokens = 0;
  std::int64_t reprocessed_log_input_tokens = 0, reprocessed_log_hit_tokens = 0;
  std::int64_t log_device_hit_tokens = 0;
};

// _SchedulerTimeAccountingSnapshot: monotonic wall time and process-wide CPU
// time have separate origins. A delayed receive event cannot recount time.
struct SchedulerTimeAccountingSnapshot {
  std::int64_t start_ns, last_sample_ns, start_process_cpu_ns;
  std::int64_t accumulate_idle_ns = 0;
  bool is_idle;
  void sample(std::int64_t now_ns, bool idle) {
    if (is_idle) accumulate_idle_ns += now_ns - last_sample_ns;
    last_sample_ns = now_ns;
    is_idle = idle;
  }
  bool should_record(std::int64_t now_ns) const {
    return now_ns - start_ns >= 1000000000;
  }
};

class SchedulerMetricsReporter {
public:
  void start_scheduler_time_accounting(std::int64_t now_ns, std::int64_t cpu_ns) {
    scheduler_time_accounting_ = {now_ns, now_ns, cpu_ns, 0, true};
  }
  [[nodiscard]] bool needs_process_cpu_time(std::int64_t now_ns) const {
    return !scheduler_time_accounting_ || scheduler_time_accounting_->should_record(now_ns);
  }
  void record_scheduler_time(bool idle, std::int64_t event_ns,
                             std::int64_t now_ns, std::int64_t cpu_ns) {
    if (!scheduler_time_accounting_) {
      scheduler_time_accounting_ = {now_ns, now_ns, cpu_ns, 0, idle};
      return;
    }
    auto& accounting = *scheduler_time_accounting_;
    event_ns = std::clamp(event_ns, accounting.last_sample_ns, now_ns);
    accounting.sample(event_ns, idle);
    accounting.sample(now_ns, idle);
    if (!accounting.should_record(now_ns)) return;
    if (accounting.accumulate_idle_ns > 0) {
      scheduler_idle_seconds_ += accounting.accumulate_idle_ns / 1e9;
      idle_time_reported_ = true;
    }
    scheduler_process_cpu_seconds_ += (cpu_ns - accounting.start_process_cpu_ns) / 1e9;
    cpu_time_reported_ = true;
    accounting = {now_ns, now_ns, cpu_ns, 0, idle};
  }
  void report_prefill_stats(const PrefillStats& stats, double now) {
    prefill_compute_tokens_ += stats.log_input_tokens;
    prefill_cache_tokens_ += stats.log_hit_tokens;
    const auto input = stats.log_input_tokens - stats.reprocessed_log_input_tokens;
    const auto hit = stats.log_hit_tokens - stats.reprocessed_log_hit_tokens;
    effective_input_tokens_ += input;
    device_hit_tokens_ += stats.log_device_hit_tokens;
    cache_hit_rate = input + hit > 0 ? static_cast<double>(hit) / (input + hit) : 0.;
    recent_cache_hit_rate = cache_hit_rate_window_.add(hit, input + hit, now);
  }
  void increment_decode_tokens(std::int64_t tokens) { decode_tokens_ += tokens; }
  void increment_forward_execution_seconds(const std::string& category, double seconds) {
    forward_execution_seconds_[category] += seconds;
    device_timer_window_gpu_time_ += seconds;
  }
  // update_device_timer / reset_device_timer_window. Completed CUDA events
  // are drained by the caller before advancing this CPU-time window.
  void update_device_timer(double now, std::uint64_t decode_log_interval) {
    if (device_timer_window_batch_count_ == 0) {
      device_timer_window_start_ = now;
      device_timer_window_gpu_time_ = 0.;
    } else if (const auto cpu_time = now - device_timer_window_start_; cpu_time > 0.) {
      fwd_occupancy = std::min(device_timer_window_gpu_time_ / cpu_time * 100., 100.);
    }
    if (++device_timer_window_batch_count_ >= decode_log_interval)
      device_timer_window_batch_count_ = 0;
  }
  void reset_device_timer_window() {
    device_timer_window_batch_count_ = 0;
    fwd_occupancy = std::numeric_limits<double>::quiet_NaN();
  }
  void observe_queue_time(double seconds) {
    ++queue_counts_[std::lower_bound(queue_time_buckets.begin(), queue_time_buckets.end(), seconds)
                    - queue_time_buckets.begin()];
    queue_sum_ += seconds;
    queue_observed_ = true;
  }
  void increment_retracted_reqs(std::int64_t input_tokens, std::int64_t output_tokens) {
    ++retracted_reqs_;
    retracted_input_tokens_ += input_tokens;
    retracted_output_tokens_ += output_tokens;
  }
  [[nodiscard]] json::Value histograms() const {
    if (!queue_observed_) return json::Value(json::Value::Object{});
    json::Value::Array counts;
    for (const auto count : queue_counts_) counts.emplace_back(count);
    return json::Value(json::Value::Object{{"queue_time_seconds", json::Value(json::Value::Object{
        {"counts", json::Value(std::move(counts))}, {"sum", json::Value(queue_sum_)}})}});
  }
  void increment_cuda_graph_pass(bool prefill, bool graph) {
    ++graph_passes_[(prefill ? 2 : 0) + (graph ? 1 : 0)];
    is_cuda_graph = graph;
  }
  [[nodiscard]] json::Value counters() const {
    using json::Value;
    auto result = Value::Object{
        {"realtime_tokens_total", Value(Value::Object{
            {"prefill_compute", Value(prefill_compute_tokens_)},
            {"prefill_cache", Value(prefill_cache_tokens_)}, {"decode", Value(decode_tokens_)}})},
        {"prefill_effective_tokens_total", Value(Value::Object{
            {"input", Value(effective_input_tokens_)}, {"device_hit", Value(device_hit_tokens_)},
            {"host_hit", Value(std::int64_t{0})}, {"storage_hit", Value(std::int64_t{0})}})},
        {"cuda_graph_passes_total", Value(Value::Object{
            {"decode_none", Value(graph_passes_[0])}, {"decode_cuda_graph", Value(graph_passes_[1])},
            {"prefill_none", Value(graph_passes_[2])}, {"prefill_cuda_graph", Value(graph_passes_[3])}})}};
    if (idle_time_reported_)
      result.emplace("scheduler_idle_seconds_total", Value(scheduler_idle_seconds_));
    if (cpu_time_reported_)
      result.emplace("scheduler_process_cpu_seconds_total", Value(scheduler_process_cpu_seconds_));
    if (retracted_reqs_ > 0) {
      result.emplace("num_retracted_requests_total", Value(retracted_reqs_));
      result.emplace("num_retracted_input_tokens_total", Value(retracted_input_tokens_));
      result.emplace("num_retracted_output_tokens_total", Value(retracted_output_tokens_));
    }
    if (!forward_execution_seconds_.empty()) {
      Value::Object categories;
      for (const auto& [category, seconds] : forward_execution_seconds_)
        categories.emplace(category, Value(seconds));
      result.emplace("forward_execution_seconds_total", Value(std::move(categories)));
    }
    return Value(std::move(result));
  }
  double cache_hit_rate = 0., recent_cache_hit_rate = 0.;
  double fwd_occupancy = std::numeric_limits<double>::quiet_NaN();
  bool is_cuda_graph = false;
private:
  std::optional<SchedulerTimeAccountingSnapshot> scheduler_time_accounting_;
  double scheduler_idle_seconds_ = 0., scheduler_process_cpu_seconds_ = 0.;
  bool idle_time_reported_ = false, cpu_time_reported_ = false;
  CacheHitRateWindow cache_hit_rate_window_;
  std::int64_t prefill_compute_tokens_ = 0, prefill_cache_tokens_ = 0, decode_tokens_ = 0;
  std::int64_t effective_input_tokens_ = 0, device_hit_tokens_ = 0;
  std::int64_t graph_passes_[4]{};
  std::map<std::string, double> forward_execution_seconds_;
  double device_timer_window_gpu_time_ = 0., device_timer_window_start_ = 0.;
  std::uint64_t device_timer_window_batch_count_ = 0;
  std::array<std::int64_t, queue_time_buckets.size() + 1> queue_counts_{};
  double queue_sum_ = 0.;
  bool queue_observed_ = false;
  std::int64_t retracted_reqs_ = 0, retracted_input_tokens_ = 0, retracted_output_tokens_ = 0;
};
} // namespace qvac_grid
