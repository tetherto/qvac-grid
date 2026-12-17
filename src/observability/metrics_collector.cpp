#include "qvac_grid/observability/metrics_collector.h"
#include "qvac_grid/observability/metric_buckets.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <iomanip>

namespace qvac_grid {
namespace {
const std::vector<double> token_buckets{100,300,500,700,1000,1500,2000,3000,4000,5000,
  6000,7000,8000,9000,10000,12500,15000,17500,20000,22500,25000,27500,30000,35000,
  40000,60000,80000,100000,200000,300000,400000,600000,800000,1000000,1100000};
const std::vector<double> ttft_buckets{.1,.2,.4,.6,.8,1,2,4,6,8,10,20,40,60,80,100,200,400};
const std::vector<double> e2e_buckets{.1,.2,.4,.6,.8,1,2,4,6,8,10,20,40,60,80,100,200,400,600,1200,1800,2400};
const std::vector<double> itl_buckets{.002,.004,.006,.008,.010,.015,.020,.025,.030,.035,.040,
  .060,.080,.100,.200,.400,.600,.800,1,2,4,6,8};
const std::vector<double> loads_buckets{.0001,.0005,.001,.005,.01,.05,.1,.5,1};
std::string number(double value) {
  if (std::isnan(value)) return "NaN";
  if (std::isinf(value)) return value > 0 ? "+Inf" : "-Inf";
  std::ostringstream out;
  out << std::setprecision(15) << value;
  return out.str();
}
std::string label_text(const MetricLabels& labels) {
  std::string text;
  for (const auto& [key, value] : labels) {
    if (!text.empty()) text += ',';
    text += key + "=\"";
    for (char c : value) {
      if (c == '\\' || c == '"') text += '\\';
      if (c == '\n') text += "\\n";
      else text += c;
    }
    text += '"';
  }
  return text.empty() ? "" : "{" + text + "}";
}
MetricLabels stream_labels(MetricLabels labels, bool stream) {
  labels["is_streaming"] = stream ? "true" : "false";
  return labels;
}
}
void MetricsCollector::counter(std::string_view name, const MetricLabels& labels, double amount) {
  if (amount < 0) throw std::invalid_argument("counter cannot decrease");
  std::lock_guard lock(mutex_);
  auto& metric = metrics_[std::string(name)]; metric.type = "counter";
  metric.samples[labels].value += amount;
}
void MetricsCollector::gauge(std::string_view name, const MetricLabels& labels, double value) {
  std::lock_guard lock(mutex_);
  auto& metric = metrics_[std::string(name)]; metric.type = "gauge";
  metric.samples[labels].value = value;
}
void MetricsCollector::histogram(std::string_view name, const MetricLabels& labels,
    std::span<const double> bounds, double value, std::size_t count) {
  std::lock_guard lock(mutex_);
  auto& metric = metrics_[std::string(name)]; metric.type = "histogram";
  if (metric.bounds.empty()) metric.bounds.assign(bounds.begin(), bounds.end());
  auto& sample = metric.samples[labels];
  sample.buckets.resize(metric.bounds.size() + 1);
  const auto bucket = std::lower_bound(metric.bounds.begin(), metric.bounds.end(), value) - metric.bounds.begin();
  sample.buckets[bucket] += count;
  sample.sum += value * count; sample.count += count;
}
void MetricsCollector::merge_histogram(std::string_view name, const MetricLabels& labels,
    std::span<const double> bounds, std::span<const std::int64_t> counts, double sum) {
  if (counts.size() != bounds.size() + 1)
    throw std::invalid_argument("histogram bucket count does not match bounds");
  std::lock_guard lock(mutex_);
  auto& metric = metrics_[std::string(name)]; metric.type = "histogram";
  if (metric.bounds.empty()) metric.bounds.assign(bounds.begin(), bounds.end());
  auto& sample = metric.samples[labels];
  sample.buckets.resize(counts.size());
  for (std::size_t i = 0; i < counts.size(); ++i) {
    sample.buckets[i] += counts[i];
    sample.count += counts[i];
  }
  sample.sum += sum;
}
std::string MetricsCollector::render() const {
  std::lock_guard lock(mutex_);
  std::string output;
  for (const auto& [name, metric] : metrics_) {
    const auto& family = name;
    output += "# TYPE " + family + ' ' + metric.type + '\n';
    for (const auto& [labels, sample] : metric.samples) {
      if (metric.type != "histogram") {
        output += name + label_text(labels) + ' ' + number(sample.value) + '\n';
        continue;
      }
      std::uint64_t count = 0;
      for (std::size_t i = 0; i < sample.buckets.size(); ++i) {
        count += sample.buckets[i];
        auto with_bound = labels;
        with_bound["le"] = i < metric.bounds.size() ? number(metric.bounds[i]) : "+Inf";
        output += name + "_bucket" + label_text(with_bound) + ' ' + std::to_string(count) + '\n';
      }
      output += name + "_count" + label_text(labels) + ' ' + std::to_string(sample.count) + '\n';
      output += name + "_sum" + label_text(labels) + ' ' + number(sample.sum) + '\n';
    }
  }
  return output;
}

TokenizerMetricsCollector::TokenizerMetricsCollector(std::string model_name, bool priority_scheduling)
    : labels_{{"model_name", std::move(model_name)}, {"engine_type", "unified"}} {
  if (priority_scheduling) labels_["priority"] = "";
}
MetricLabels TokenizerMetricsCollector::request_labels(std::string_view priority) const {
  auto labels = labels_;
  if (labels.contains("priority")) labels["priority"] = priority;
  return labels;
}
void TokenizerMetricsCollector::observe_one_finished_request(const MetricLabels& labels,
    std::size_t prompt, std::size_t generation, std::size_t cached, double e2e,
    bool grammar, std::size_t verifies, bool stream, const double* tpot) {
  const auto streaming = stream_labels(labels, stream);
  metrics_.counter("sglang:prompt_tokens_total", streaming, prompt);
  metrics_.counter("sglang:generation_tokens_total", streaming, generation);
  metrics_.counter("sglang:num_requests_total", streaming, 1);
  if (verifies) metrics_.counter("sglang:spec_verify_calls_total", labels, verifies);
  if (cached) {
    auto source = labels; source["cache_source"] = "total";
    metrics_.counter("sglang:cached_tokens_total", source, cached);
  }
  if (grammar) metrics_.counter("sglang:num_so_requests_total", labels, 1);
  metrics_.histogram("sglang:e2e_request_latency_seconds", streaming, e2e_buckets, e2e);
  if (tpot) metrics_.histogram("sglang:request_time_per_output_token_seconds", streaming, itl_buckets, *tpot);
  metrics_.histogram("sglang:prompt_tokens_histogram", labels, token_buckets, prompt);
  metrics_.histogram("sglang:uncached_prompt_tokens_histogram", labels, token_buckets, prompt - cached);
  metrics_.histogram("sglang:generation_tokens_histogram", labels, token_buckets, generation);
}
void TokenizerMetricsCollector::observe_time_to_first_token(const MetricLabels& labels, double value, bool stream) {
  metrics_.histogram("sglang:time_to_first_token_seconds", stream_labels(labels, stream), ttft_buckets, value);
}
void TokenizerMetricsCollector::observe_inter_token_latency(const MetricLabels& labels, double interval, std::int64_t count) {
  if (count > 0) metrics_.histogram("sglang:inter_token_latency_seconds", labels, itl_buckets, interval / count, count);
}
void TokenizerMetricsCollector::observe_one_aborted_request() {
  metrics_.counter("sglang:num_aborted_requests_total", labels_, 1);
}
void TokenizerMetricsCollector::observe_get_loads(double seconds) {
  metrics_.histogram("sglang:get_loads_duration_seconds", labels_, loads_buckets, seconds);
}
double TokenizerMetricsCollector::monotonic_seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void TokenizerMetricsCollector::register_request(const GenerationRequest& request, double now) {
  RequestState state;
  state.labels = request_labels(request.priority ? std::to_string(*request.priority) : "");
  state.start = state.last = now;
  state.stream = request.stream;
  state.grammar = !request.sampling.constraint_kind.empty();
  std::lock_guard lock(requests_mutex_);
  requests_.emplace(request.request_id, std::move(state));
}
void TokenizerMetricsCollector::remove_request(std::string_view rid) {
  std::lock_guard lock(requests_mutex_);
  requests_.erase(std::string(rid));
}
void TokenizerMetricsCollector::observe_output(const GenerationResult& result, double now) {
  std::lock_guard lock(requests_mutex_);
  const auto found = requests_.find(result.request_id);
  if (found == requests_.end()) return;
  auto& state = found->second;
  const auto tokens = result.output_token_ids.size();
  const bool abort = result.finish_reason && (result.finish_reason->kind == GenerationFinishReasonKind::Abort ||
      result.finish_reason->kind == GenerationFinishReasonKind::Error);
  if (!state.ttft_observed) {
    if (!abort) {
      state.ttft_observed = true;
      state.first = state.last = now;
      state.last_completion_tokens = tokens;
      observe_time_to_first_token(state.labels, now - state.start, state.stream);
    }
  } else {
    const auto delta = static_cast<std::int64_t>(tokens) - state.last_completion_tokens;
    observe_inter_token_latency(state.labels, now - state.last, delta);
    if (delta != 0) {
      state.last = now;
      state.last_completion_tokens = tokens;
    }
  }
  if (result.finish_reason) {
    const double tpot = tokens > 1 ? (now - state.first) / (tokens - 1) : 0;
    const bool has_tpot = !abort && state.ttft_observed && tokens > 1 && now > state.first;
    observe_one_finished_request(state.labels, result.prompt_token_ids.size(), tokens,
        result.radix_prefix_tokens, now - state.start, state.grammar, result.spec_verify_ct,
        state.stream, has_tpot ? &tpot : nullptr);
    requests_.erase(found);
  }
}
std::vector<SchedulerMetricRanks> scheduler_metric_ranks(const ParallelTopology& topology) {
  std::vector<SchedulerMetricRanks> result;
  for (std::int64_t dp = 0; dp < topology.attn_dp_size(); ++dp) {
    const auto leader = topology.scheduler_leader(dp);
    result.push_back({leader, 0, topology.moe_ep_rank(leader),
        topology.attn_dp_size() > 1 ? std::optional(dp) : std::nullopt});
  }
  return result;
}
SchedulerMetricsCollector::SchedulerMetricsCollector(std::string model_name, bool priority_scheduling,
    std::vector<SchedulerMetricRanks> schedulers) {
  if (schedulers.empty()) throw std::invalid_argument("scheduler metrics need at least one scheduler");
  for (const auto& ranks : schedulers) {
    Scheduler scheduler;
    scheduler.labels = {{"model_name", model_name}, {"engine_type", "unified"},
        {"tp_rank", std::to_string(ranks.tp_rank)}, {"pp_rank", std::to_string(ranks.pp_rank)},
        {"moe_ep_rank", std::to_string(ranks.moe_ep_rank)}};
    if (priority_scheduling) scheduler.labels["priority"] = "";
    if (ranks.dp_rank) scheduler.labels["dp_rank"] = std::to_string(*ranks.dp_rank);
    for (const auto mode : {"input", "device_hit", "host_hit", "storage_hit"}) {
      auto labels = scheduler.labels; labels["mode"] = mode;
      metrics_.counter("sglang:prefill_effective_tokens_total", labels, 0);
    }
    schedulers_.push_back(std::move(scheduler));
  }
}
void SchedulerMetricsCollector::log_stats(const LoadSnapshot& load) {
  std::lock_guard lock(stats_mutex_);
  if (load.dp_rank < 0 || static_cast<std::size_t>(load.dp_rank) >= schedulers_.size())
    throw std::out_of_range("load snapshot from unknown DP rank " + std::to_string(load.dp_rank));
  auto& scheduler = schedulers_[load.dp_rank];
  const auto& rank_labels = scheduler.labels;
  // Concurrent scrapes can acquire snapshots in one order and enter this
  // collector in another. An older snapshot is not a scheduler restart.
  if (load.timestamp < scheduler.last_snapshot_time) return;
  scheduler.last_snapshot_time = load.timestamp;
  const auto gauge = [&](std::string_view name, double value) {
    metrics_.gauge("sglang:" + std::string(name), rank_labels, value);
  };
  log_gauge_queue_count(scheduler, "sglang:num_running_reqs", load.num_running_reqs, load.running_by_priority);
  log_gauge_queue_count(scheduler, "sglang:num_queue_reqs", load.num_waiting_reqs, load.waiting_by_priority);
  gauge("num_grammar_queue_reqs", load.queues.is_null() ? 0 : load.queues.at("grammar").integer());
  gauge("gen_throughput", load.gen_throughput); gauge("cache_hit_rate", load.cache_hit_rate);
  gauge("num_used_tokens", load.num_used_tokens);
  gauge("kv_available_tokens", load.kv_available_tokens);
  gauge("kv_evictable_tokens", load.kv_evictable_tokens);
  gauge("mamba_available_tokens", load.mamba_available_tokens);
  gauge("mamba_evictable_tokens", load.mamba_evictable_tokens);
  gauge("mamba_used_tokens", load.mamba_used_tokens);
  // Scheduler stats defaults are emitted even when a facility (PD, for example)
  // is disabled. Refresh every report so gauges cannot retain an obsolete value
  // after the scheduler stops supplying an optional field.
  for (const auto name : {"decode_sum_seq_lens", "token_usage", "full_token_usage",
      "swa_token_usage", "mamba_usage", "kv_used_tokens", "swa_available_tokens",
      "swa_evictable_tokens", "swa_used_tokens", "spec_accept_length", "spec_accept_rate",
      "spec_cap_length", "spec_block_accept_length", "spec_num_steps", "spec_num_draft_tokens",
      "num_retracted_reqs", "num_paused_reqs", "num_decode_deferred_kv_release_reqs",
      "pending_prealloc_token_usage", "prealloc_full_token_usage", "prealloc_swa_token_usage",
      "utilization", "new_token_ratio", "is_cuda_graph", "num_unique_running_routing_keys"}) {
    const auto found = load.scheduler_metrics.object().find(name);
    gauge(name, found == load.scheduler_metrics.object().end() ? 0. : found->second.number());
  }
  const auto occupancy = load.scheduler_metrics.object().find("fwd_occupancy");
  gauge("fwd_occupancy", occupancy == load.scheduler_metrics.object().end()
      ? std::numeric_limits<double>::quiet_NaN() : occupancy->second.number());
  // The unified engine has no disaggregated queues, but still exports their
  // totals (zero) and the same known-priority zero series.
  for (const auto name : {"num_prefill_bootstrap_queue_reqs", "num_prefill_inflight_queue_reqs",
      "num_decode_prealloc_queue_reqs", "num_decode_transfer_queue_reqs", "num_decode_host_receive_queue_reqs"})
    log_gauge_queue_count(scheduler, "sglang:" + std::string(name), 0, json::Value(json::Value::Object{}));
  gauge("max_total_num_tokens", load.max_total_num_tokens);
  for (const auto& [name, value] : load.scheduler_metrics.object())
    if (value.is_number()) gauge(name, value.number());
  // One sample per window pool, under the window's name.
  for (const auto name : {"max_total_num_tokens_window", "window_token_usage",
      "window_available_tokens", "window_evictable_tokens", "window_used_tokens"}) {
    const auto found = load.scheduler_metrics.object().find(name);
    if (found == load.scheduler_metrics.object().end()) continue;
    for (const auto& [window, value] : found->second.object()) {
      auto labels = rank_labels; labels["window"] = window;
      metrics_.gauge("sglang:" + std::string(name), labels, value.number());
    }
  }
  if (const auto phases = load.scheduler_metrics.object().find("graph_memory_usage_gb");
      phases != load.scheduler_metrics.object().end()) {
    for (const auto& [phase, value] : phases->second.object()) {
      auto labels = rank_labels; labels["phase"] = phase;
      metrics_.gauge("sglang:graph_memory_usage_gb", labels, value.number());
    }
  }
  for (const auto& [name, modes] : load.scheduler_counters.object()) {
    if (modes.is_number()) {
      auto& last = scheduler.last_counters[{name, ""}];
      const double current = modes.number();
      metrics_.counter("sglang:" + name, rank_labels, current >= last ? current - last : current);
      last = current;
      continue;
    }
    for (const auto& [mode, value] : modes.object()) {
      auto& last = scheduler.last_counters[{name, mode}];
      const double current = value.number();
      if (current == 0 && last == 0) continue;
      auto labels = rank_labels;
      labels[name == "forward_execution_seconds_total" ? "category" : "mode"] = mode;
      // Snapshot counters belong to a scheduler process. A restarted process
      // begins at zero; repeated scrapes of the same snapshot add nothing.
      metrics_.counter("sglang:" + name, labels, current >= last ? current - last : current);
      last = current;
    }
  }
  for (const auto& [name, value] : load.scheduler_histograms.object()) {
    if (name != "queue_time_seconds")
      throw std::invalid_argument("unsupported scheduler histogram: " + name);
    auto& last = scheduler.last_histograms[name];
    std::vector<std::int64_t> counts;
    for (const auto& count : value.at("counts").array()) counts.push_back(count.integer());
    const auto sum = value.at("sum").number();
    auto delta = counts;
    const bool restarted = last.counts.size() == counts.size() &&
        !std::equal(counts.begin(), counts.end(), last.counts.begin(), std::greater_equal<>());
    if (!restarted && last.counts.size() == counts.size())
      for (std::size_t i = 0; i < counts.size(); ++i) delta[i] -= last.counts[i];
    metrics_.merge_histogram("sglang:" + name, rank_labels, queue_time_buckets, delta,
        !restarted ? sum - last.sum : sum);
    last = {std::move(counts), sum};
  }
}
void SchedulerMetricsCollector::log_gauge_queue_count(Scheduler& scheduler, std::string_view name,
    std::int64_t total, const json::Value& by_priority) {
  metrics_.gauge(name, scheduler.labels, total);
  if (!scheduler.labels.contains("priority") || by_priority.is_null()) return;
  for (const auto& [priority, count] : by_priority.object())
    scheduler.known_priorities.insert(priority);
  // Priorities seen in either queue are retained; absent ones read zero.
  for (const auto& priority : scheduler.known_priorities) {
    auto labels = scheduler.labels;
    labels["priority"] = priority;
    const auto found = by_priority.object().find(priority);
    metrics_.gauge(name, labels, found == by_priority.object().end() ? 0 : found->second.integer());
  }
}
} // namespace qvac_grid
