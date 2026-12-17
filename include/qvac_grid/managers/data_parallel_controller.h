#pragma once

#include "qvac_grid/managers/load_snapshot.h"
#include "qvac_grid/distributed/parallel_topology.h"

#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace qvac_grid {

// Data-parallel controller. Controller state is independent of each shard's
// SchedulerLoop, pools and request ownership.
enum class LoadBalanceMethod { ROUND_ROBIN, FOLLOW_BOOTSTRAP_ROOM, TOTAL_REQUESTS, TOTAL_TOKENS };
[[nodiscard]] LoadBalanceMethod parse_load_balance_method(std::string_view method);

class DPBudget final {
public:
  explicit DPBudget(std::size_t num_dp_ranks);
  void update_budget(std::span<const LoadSnapshot> loads);
  [[nodiscard]] std::optional<std::size_t> dispatch(
      LoadBalanceMethod method, std::int64_t estimated_tokens = 0);
  [[nodiscard]] const auto& total_requests() const { return total_requests_; }
  [[nodiscard]] const auto& total_tokens() const { return total_tokens_; }
private:
  std::vector<std::int64_t> total_requests_, total_tokens_;
  std::vector<double> last_timestamp_;
};

class DataParallelController final {
public:
  // View of existing request metadata, not an IPC message or request owner.
  // estimated_tokens is len(input_ids), or len(input_embeds) when IDs are absent.
  struct RequestRouting {
    std::optional<std::int64_t> routed_dp_rank;
    std::optional<std::int64_t> bootstrap_room;
    std::int64_t estimated_tokens = 0;
    bool is_health_check = false;
  };
  using LoadReader = std::function<std::vector<LoadSnapshot>()>;
  using Clock = std::function<double()>;
  using Dispatch = std::function<void(std::size_t, const RequestRouting&)>;

  // One-node attention-DP core. The owning event loop sends to the returned
  // DP slots, whose TP leaders are ParallelTopology::scheduler_leader(slot).
  // No serving caller until launcher/scheduler integration is complete.
  DataParallelController(ParallelTopology topology, LoadBalanceMethod method,
                         bool local_control_broadcast, LoadReader read_loads,
                         Clock clock = {});
  [[nodiscard]] std::size_t dispatch(const RequestRouting& request,
                                     bool refresh_load_budget = true);
  void dispatch_batch_generate(std::span<const RequestRouting> requests, const Dispatch& send);
  void dispatch_batch_embedding(std::span<const RequestRouting> requests, const Dispatch& send);
  // A malformed status vector is ignored, leaving the previous state intact.
  void update_active_ranks(std::span<const bool> status);
  [[nodiscard]] std::vector<std::size_t> control_workers() const;
  [[nodiscard]] const auto& all_workers() const { return active_workers_; }
  [[nodiscard]] const DPBudget& dp_budget() const { return dp_budget_; }

private:
  void refresh_load_budget();
  [[nodiscard]] std::optional<std::size_t> maybe_external_dp_rank_routing(
      const RequestRouting& request) const;
  [[nodiscard]] std::size_t dispatch_health_check(const RequestRouting& request);
  [[nodiscard]] std::size_t round_robin_scheduler(const RequestRouting& request);
  [[nodiscard]] std::size_t follow_bootstrap_room_scheduler(const RequestRouting& request) const;
  void dispatch_batch(std::span<const RequestRouting> requests, bool refresh, const Dispatch& send);

  ParallelTopology topology_;
  LoadBalanceMethod load_balance_method_;
  bool refresh_load_budget_on_dispatch_;
  std::size_t control_message_step_;
  std::size_t round_robin_counter_ = 0, health_round_robin_counter_ = 0;
  std::vector<std::size_t> active_workers_;
  DPBudget dp_budget_;
  LoadReader read_loads_;
  Clock clock_;
  double last_refresh_time_ = 0;
};

}  // namespace qvac_grid
