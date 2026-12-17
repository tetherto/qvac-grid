#pragma once
#include "qvac_grid/distributed/parallel_topology.h"
#include "qvac_grid/managers/io_struct.h"
#include "qvac_grid/managers/load_snapshot.h"
#include <chrono>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {
using MetricLabels = std::map<std::string, std::string>;

// Native Prometheus exposition. Label values are always escaped, and
// histogram buckets are cumulative on export.
class MetricsCollector {
public:
  void counter(std::string_view name, const MetricLabels& labels, double amount);
  void gauge(std::string_view name, const MetricLabels& labels, double value);
  void histogram(std::string_view name, const MetricLabels& labels,
                 std::span<const double> bounds, double value, std::size_t count = 1);
  void merge_histogram(std::string_view name, const MetricLabels& labels,
                 std::span<const double> bounds, std::span<const std::int64_t> counts, double sum);
  [[nodiscard]] std::string render() const;
private:
  struct Sample {
    double value = 0, sum = 0;
    std::uint64_t count = 0;
    std::vector<std::uint64_t> buckets;
  };
  struct Metric {
    std::string type;
    std::vector<double> bounds;
    std::map<MetricLabels, Sample> samples;
  };
  mutable std::mutex mutex_;
  std::map<std::string, Metric> metrics_;
};

class TokenizerMetricsCollector {
public:
  TokenizerMetricsCollector(std::string model_name, bool priority_scheduling);
  [[nodiscard]] MetricLabels request_labels(std::string_view priority = {}) const;
  void observe_one_finished_request(const MetricLabels& labels,
      std::size_t prompt_tokens, std::size_t generation_tokens, std::size_t cached_tokens,
      double e2e_latency, bool has_grammar, std::size_t spec_verify_ct, bool is_streaming,
      const double* time_per_output_token = nullptr);
  void observe_time_to_first_token(const MetricLabels& labels, double value, bool stream);
  void observe_inter_token_latency(const MetricLabels& labels, double interval, std::int64_t num_new_tokens);
  void observe_one_aborted_request();
  void observe_get_loads(double seconds);
  void register_request(const GenerationRequest& request,
      double now = monotonic_seconds());
  void remove_request(std::string_view rid);
  void observe_output(const GenerationResult& result,
      double now = monotonic_seconds());
  [[nodiscard]] static double monotonic_seconds();
  [[nodiscard]] std::string render() const { return metrics_.render(); }
private:
  MetricLabels labels_;
  MetricsCollector metrics_;
  struct RequestState {
    MetricLabels labels;
    double start = 0, first = 0, last = 0;
    bool ttft_observed = false, stream = false, grammar = false;
    std::size_t last_completion_tokens = 0;
  };
  std::mutex requests_mutex_;
  std::map<std::string, RequestState> requests_;
};

// The ranks naming one scheduler's metric series. Only attention DP sets
// dp_rank.
struct SchedulerMetricRanks {
  std::int64_t tp_rank = 0, pp_rank = 0, moe_ep_rank = 0;
  std::optional<std::int64_t> dp_rank;
};
// One entry per scheduler, indexed by attention DP rank: each DP rank's
// attention TP leader reports its shard's load.
[[nodiscard]] std::vector<SchedulerMetricRanks> scheduler_metric_ranks(const ParallelTopology& topology);

// Every scheduler's snapshots export under that scheduler's rank labels, one
// series per scheduler; LoadSnapshot::dp_rank selects the scheduler.
class SchedulerMetricsCollector {
public:
  SchedulerMetricsCollector(std::string model_name, bool priority_scheduling,
                            std::vector<SchedulerMetricRanks> schedulers = {SchedulerMetricRanks{}});
  void log_stats(const LoadSnapshot& load);
  [[nodiscard]] std::string render() const { return metrics_.render(); }
private:
  struct HistogramSnapshot { std::vector<std::int64_t> counts; double sum = 0.; };
  struct Scheduler {
    MetricLabels labels;
    std::set<std::string> known_priorities;
    std::map<std::pair<std::string, std::string>, double> last_counters;
    std::map<std::string, HistogramSnapshot> last_histograms;
    double last_snapshot_time = 0.;
  };
  MetricsCollector metrics_;
  std::mutex stats_mutex_;
  std::vector<Scheduler> schedulers_;
  void log_gauge_queue_count(Scheduler& scheduler, std::string_view name, std::int64_t total,
                            const json::Value& by_priority);
};
} // namespace qvac_grid
