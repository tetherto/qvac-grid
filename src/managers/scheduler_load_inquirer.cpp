#include "qvac_grid/managers/scheduler_load_inquirer.h"
#include <algorithm>
#include <cmath>
#include <map>

namespace qvac_grid {
LoadSnapshot SchedulerLoadInquirer::get_loads() const {
  auto result = snapshot;
  result.timestamp = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
  result.num_running_reqs = scheduler.running_batch().reqs.size();
  result.num_waiting_reqs = scheduler.waiting_queue().size();
  if (scheduler.config().enable_priority_scheduling) {
    const auto by_priority = [](const auto& reqs) {
      std::map<std::string, std::int64_t> counts;
      for (const auto& req : reqs)
        ++counts[req->priority ? std::to_string(*req->priority) : "None"];
      json::Value::Object values;
      for (const auto& [priority, count] : counts)
        values.emplace(priority, json::Value(count));
      return json::Value(std::move(values));
    };
    result.running_by_priority = by_priority(scheduler.running_batch().reqs);
    result.waiting_by_priority = by_priority(scheduler.waiting_queue());
  }
  result.num_total_tokens = result.num_used_tokens;
  result.num_waiting_uncached_tokens = 0;
  for (const auto& req : scheduler.waiting_queue()) {
    result.num_total_tokens += req->sequence_length();
    result.num_waiting_uncached_tokens += waiting_queue_prefix_matched
        ? std::max<std::int64_t>(0, req->sequence_length() - req->num_matched_prefix_tokens)
        : static_cast<std::int64_t>(req->sequence_length() *
            (1.0 - (recent_cache_hit_rate >= 0 ? recent_cache_hit_rate : result.cache_hit_rate)));
  }
  if (const auto& req = scheduler.chunked_req())
    result.num_waiting_uncached_tokens += std::max<std::int64_t>(0,
        req->sequence_length() - req->kv.kv_committed_len);
  result.num_active_tokens = result.num_total_tokens;
  result.queues = json::Value(json::Value::Object{
      {"waiting", json::Value(result.num_waiting_reqs)},
      {"grammar", json::Value(static_cast<std::int64_t>(grammar_queue_size))},
      {"paused", json::Value(std::int64_t{0})}, {"retracted", json::Value(std::int64_t{0})},
      {"prealloc_ready", json::Value(std::int64_t{0})}});
  result.disaggregation = json::Value(json::Value::Object{
      {"mode", json::Value(std::string("null"))},
      {"prefill_bootstrap_queue_reqs", json::Value(std::int64_t{0})},
      {"prefill_inflight_queue_reqs", json::Value(std::int64_t{0})},
      {"decode_prealloc_queue_reqs", json::Value(std::int64_t{0})},
      {"decode_transfer_queue_reqs", json::Value(std::int64_t{0})},
      {"decode_retracted_queue_reqs", json::Value(std::int64_t{0})},
      {"kv_transfer_speed_gb_s", json::Value(0.)}, {"kv_transfer_latency_ms", json::Value(0.)}});
  const auto round = [](double value, double scale) { return std::nearbyint(value * scale) / scale; };
  result.token_usage = round(result.token_usage, 10000);
  result.cache_hit_rate = round(result.cache_hit_rate, 10000);
  result.utilization = round(result.utilization, 10000);
  result.gen_throughput = round(result.gen_throughput, 100);
  return result;
}
} // namespace qvac_grid
