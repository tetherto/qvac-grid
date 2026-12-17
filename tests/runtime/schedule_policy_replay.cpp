#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"
#include <iostream>
#include <numeric>
#include <unordered_map>
using namespace qvac_grid;
int main() {
  std::string name;
  bool priority, low;
  std::uint64_t seed, processed;
  std::size_t count, running_count;
  const std::unordered_map<std::string, SchedulePolicyKind> policies{
      {"fcfs", SchedulePolicyKind::kFcfs}, {"lpm", SchedulePolicyKind::kLongestPrefixMatch},
      {"hrrn", SchedulePolicyKind::kHrrn}, {"random", SchedulePolicyKind::kRandom},
      {"lof", SchedulePolicyKind::kLongestOutput}, {"dfs-weight", SchedulePolicyKind::kDfsWeight},
      {"routing-key", SchedulePolicyKind::kRoutingKey}};
  while (std::cin >> name >> priority >> low >> seed >> processed >> count >> running_count) {
    if (name == "dfs-tree") {
      CacheInitParams params;
      params.tree_components = {unified_cache::ComponentType::FULL};
      UnifiedRadixCache cache({}, params);
      for (std::size_t i = 0; i < count; ++i) {
        std::size_t length;
        std::cin >> length;
        std::vector<std::int64_t> key(length);
        for (auto &token : key) std::cin >> token;
        cache.insert(key, std::vector<std::int32_t>(length, 1), std::nullopt, 0);
      }
      std::vector<RadixNodeId> nodes;
      for (std::size_t i = 0; i < running_count; ++i) {
        std::size_t length;
        std::cin >> length;
        std::vector<std::int64_t> key(length);
        for (auto &token : key) std::cin >> token;
        nodes.push_back(cache.match_prefix(key).last_node);
      }
      for (auto index : cache.dfs_weight_order(nodes)) std::cout << index << ' ';
      std::cout << '\n';
      continue;
    }
    std::vector<ReqPtr> queue;
    std::unordered_map<std::string, std::int64_t> device_matches;
    ScheduleBatch running;
    for (std::size_t i = 0; i < count + running_count; ++i) {
      std::string rid, route, extra;
      std::int64_t length, output, matched, prio, arrival, stamp, token, device;
      std::cin >> rid >> route >> extra >> length >> output >> matched >> prio >> arrival >> stamp >> token >> device;
      device_matches[rid] = device;
      auto req = std::make_shared<Req>(rid, std::vector<SchedulerTokenId>(length, token), output);
      req->routing_key = route == "-" ? "" : route;
      req->extra_key = extra == "-" ? "" : extra;
      req->num_matched_prefix_tokens = matched;
      req->priority = prio;
      req->arrival_processed_tokens = arrival;
      req->wait_queue_entry_time = Req::Clock::time_point(std::chrono::seconds(stamp));
      req->last_node = token;
      (i < count ? queue : running.reqs).push_back(req);
    }
    if (!policies.contains(name)) { std::cout << "rejected\n"; continue; }
    SchedulePolicy policy(policies.at(name), priority, low, seed);
    // The cache traversal is a separate port: verify the policy delegates its
    // request order to that boundary, including repeated terminal nodes.
    policy.calc_priority(queue, [&](const Req &r) {
      return PrefixObservation{r.num_matched_prefix_tokens, r.last_node, device_matches.at(r.rid)};
    }, &running, processed, [](const auto &reqs) {
      std::vector<std::size_t> order(reqs.size());
      std::iota(order.rbegin(), order.rend(), 0);
      return order;
    });
    for (const auto &req : queue) std::cout << req->rid << ' ';
    std::cout << '\n';
  }
  return std::cin.eof() ? 0 : 1;
}
