#include "qvac_grid/managers/data_parallel_controller.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace qvac_grid {

LoadBalanceMethod parse_load_balance_method(std::string_view method) {
  std::string name(method);
  for (auto& ch : name) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  if (name == "ROUND_ROBIN") return LoadBalanceMethod::ROUND_ROBIN;
  if (name == "FOLLOW_BOOTSTRAP_ROOM") return LoadBalanceMethod::FOLLOW_BOOTSTRAP_ROOM;
  if (name == "TOTAL_REQUESTS") return LoadBalanceMethod::TOTAL_REQUESTS;
  if (name == "TOTAL_TOKENS") return LoadBalanceMethod::TOTAL_TOKENS;
  throw std::invalid_argument("Invalid load balance method: " + name);
}

DPBudget::DPBudget(std::size_t num_dp_ranks)
    : total_requests_(num_dp_ranks), total_tokens_(num_dp_ranks), last_timestamp_(num_dp_ranks) {
  if (num_dp_ranks == 0) throw std::invalid_argument("DP budget requires at least one rank");
}

void DPBudget::update_budget(std::span<const LoadSnapshot> loads) {
  for (const auto& load : loads) {
    const auto rank = static_cast<std::size_t>(load.dp_rank);
    if (load.timestamp == last_timestamp_.at(rank)) continue;
    last_timestamp_[rank] = load.timestamp;
    total_requests_[rank] = load.num_running_reqs + load.num_waiting_reqs;
    total_tokens_[rank] = load.num_total_tokens;
  }
}

std::optional<std::size_t> DPBudget::dispatch(LoadBalanceMethod method,
                                            std::int64_t estimated_tokens) {
  std::size_t target = 0;
  if (method == LoadBalanceMethod::TOTAL_REQUESTS) {
    target = std::min_element(total_requests_.begin(), total_requests_.end()) - total_requests_.begin();
  } else if (method == LoadBalanceMethod::TOTAL_TOKENS) {
    for (std::size_t rank = 1; rank < total_tokens_.size(); ++rank)
      if (std::tie(total_tokens_[rank], total_requests_[rank]) <
          std::tie(total_tokens_[target], total_requests_[target])) target = rank;
  } else {
    return std::nullopt;
  }
  ++total_requests_[target];
  total_tokens_[target] += estimated_tokens;
  return target;
}

DataParallelController::DataParallelController(
    ParallelTopology topology, LoadBalanceMethod method, bool local_control_broadcast,
    LoadReader read_loads, Clock clock)
    : topology_(std::move(topology)), load_balance_method_(method),
      refresh_load_budget_on_dispatch_(method == LoadBalanceMethod::TOTAL_REQUESTS ||
                                      method == LoadBalanceMethod::TOTAL_TOKENS),
      control_message_step_(local_control_broadcast ? 1 : topology_.tp_size()),
      active_workers_(topology_.attn_dp_size()), dp_budget_(topology_.attn_dp_size()),
      read_loads_(std::move(read_loads)), clock_(std::move(clock)) {
  std::iota(active_workers_.begin(), active_workers_.end(), 0);
  if (refresh_load_budget_on_dispatch_ && !read_loads_)
    throw std::invalid_argument("load-balanced DP routing requires scheduler load snapshots");
  if (!clock_) clock_ = [] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  };
}

void DataParallelController::refresh_load_budget() {
  const auto now = clock_();
  if (now - last_refresh_time_ < 0.02) return;
  last_refresh_time_ = now;
  dp_budget_.update_budget(read_loads_());
}

void DataParallelController::update_active_ranks(std::span<const bool> status) {
  if (status.size() != static_cast<std::size_t>(topology_.attn_dp_size())) return;
  active_workers_.clear();
  for (std::size_t rank = 0; rank < status.size(); ++rank)
    if (status[rank]) active_workers_.push_back(rank);
}

std::vector<std::size_t> DataParallelController::control_workers() const {
  std::vector<std::size_t> result;
  for (std::size_t i = 0; i < active_workers_.size(); i += control_message_step_)
    result.push_back(active_workers_[i]);
  return result;
}

std::optional<std::size_t> DataParallelController::maybe_external_dp_rank_routing(
    const RequestRouting& request) const {
  if (!request.routed_dp_rank) return std::nullopt;
  const auto rank = static_cast<std::size_t>(*request.routed_dp_rank);
  if (*request.routed_dp_rank < 0 ||
      std::find(active_workers_.begin(), active_workers_.end(), rank) == active_workers_.end())
    throw std::invalid_argument("DP rank " + std::to_string(*request.routed_dp_rank) + " is not active.");
  return rank;
}

std::size_t DataParallelController::round_robin_scheduler(const RequestRouting& request) {
  if (const auto rank = maybe_external_dp_rank_routing(request)) return *rank;
  if (active_workers_.empty()) throw std::runtime_error("No active DP workers are available for routing.");
  const auto slot = active_workers_[round_robin_counter_ % active_workers_.size()];
  round_robin_counter_ = (round_robin_counter_ + 1) % active_workers_.size();
  return slot;
}

std::size_t DataParallelController::follow_bootstrap_room_scheduler(const RequestRouting& request) const {
  if (const auto rank = maybe_external_dp_rank_routing(request)) return *rank;
  if (!request.bootstrap_room)
    throw std::invalid_argument("req.bootstrap_room should not be None. Do not send requests directly to "
                                "prefill or decode instances; send to the router instead.");
  const auto width = topology_.attn_dp_size();
  const auto remainder = *request.bootstrap_room % width;
  return remainder < 0 ? remainder + width : remainder;  // Python modulo, including negative rooms.
}

std::size_t DataParallelController::dispatch_health_check(const RequestRouting& request) {
  if (load_balance_method_ == LoadBalanceMethod::FOLLOW_BOOTSTRAP_ROOM)
    return follow_bootstrap_room_scheduler(request);
  if (const auto rank = maybe_external_dp_rank_routing(request)) return *rank;
  if (active_workers_.empty())
    throw std::runtime_error("No active DP workers are available for health checks.");
  const auto slot = active_workers_[health_round_robin_counter_ % active_workers_.size()];
  health_round_robin_counter_ = (health_round_robin_counter_ + 1) % active_workers_.size();
  return slot;
}

std::size_t DataParallelController::dispatch(const RequestRouting& request, bool refresh) {
  if (request.is_health_check) return dispatch_health_check(request);
  if (refresh && refresh_load_budget_on_dispatch_) refresh_load_budget();
  if (load_balance_method_ == LoadBalanceMethod::ROUND_ROBIN) return round_robin_scheduler(request);
  if (load_balance_method_ == LoadBalanceMethod::FOLLOW_BOOTSTRAP_ROOM)
    return follow_bootstrap_room_scheduler(request);
  if (const auto rank = maybe_external_dp_rank_routing(request)) return *rank;
  return *dp_budget_.dispatch(load_balance_method_,
      load_balance_method_ == LoadBalanceMethod::TOTAL_TOKENS ? request.estimated_tokens : 0);
}

void DataParallelController::dispatch_batch(
    std::span<const RequestRouting> requests, bool refresh, const Dispatch& send) {
  if (refresh && refresh_load_budget_on_dispatch_) refresh_load_budget();
  for (const auto& request : requests) send(dispatch(request, false), request);
}

void DataParallelController::dispatch_batch_generate(
    std::span<const RequestRouting> requests, const Dispatch& send) {
  dispatch_batch(requests, std::any_of(requests.begin(), requests.end(),
      [](const auto& request) { return !request.is_health_check; }), send);
}

void DataParallelController::dispatch_batch_embedding(
    std::span<const RequestRouting> requests, const Dispatch& send) {
  dispatch_batch(requests, true, send);
}

}  // namespace qvac_grid
