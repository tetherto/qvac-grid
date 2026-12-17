#include "qvac_grid/managers/data_parallel_controller.h"
#include "qvac_grid/entrypoints/http_json.h"

#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>

using namespace qvac_grid;
using Value = json::Value;

namespace {
template<class T> Value array(const T& values) {
  Value::Array result;
  for (const auto value : values) result.emplace_back(static_cast<std::int64_t>(value));
  return Value(std::move(result));
}
DataParallelController::RequestRouting request(const Value& value) {
  DataParallelController::RequestRouting result;
  if (!value.at("rank").is_null()) result.routed_dp_rank = value.at("rank").integer();
  if (!value.at("room").is_null()) result.bootstrap_room = value.at("room").integer();
  result.estimated_tokens = value.at("tokens").integer();
  result.is_health_check = value.at("health").boolean();
  return result;
}
Value run(const Value& test) {
  double now = 0;
  int reads = 0;
  std::vector<LoadSnapshot> loads;
  DataParallelController controller(
      ParallelTopology(test.at("tp").integer(), test.at("dp").integer()),
      parse_load_balance_method(test.at("method").string()), test.at("local").boolean(),
      [&] { ++reads; return loads; }, [&] { return now; });
  Value::Array records;
  for (const auto& op : test.at("ops").array()) {
    const auto& kind = op.at("kind").string();
    Value::Array sent;
    std::string error;
    try {
      if (kind == "time") now = op.at("value").number();
      else if (kind == "loads") {
        loads.clear();
        for (const auto& row : op.at("value").array()) {
          LoadSnapshot load;
          const auto& a = row.array();
          load.dp_rank = a[0].integer(); load.timestamp = a[1].number();
          load.num_running_reqs = a[2].integer(); load.num_waiting_reqs = a[3].integer();
          load.num_total_tokens = a[4].integer();
          loads.push_back(load);
        }
      } else if (kind == "status") {
        const auto& a = op.at("value").array();
        auto status = std::make_unique<bool[]>(a.size());
        for (std::size_t i = 0; i < a.size(); ++i) status[i] = a[i].boolean();
        controller.update_active_ranks({status.get(), a.size()});
      } else if (kind == "one") {
        sent.emplace_back(static_cast<std::int64_t>(controller.dispatch(request(op.at("value")))));
      } else if (kind == "generate" || kind == "embedding") {
        std::vector<DataParallelController::RequestRouting> requests;
        for (const auto& item : op.at("value").array()) requests.push_back(request(item));
        const auto send = [&](std::size_t slot, const auto&) {
          sent.emplace_back(static_cast<std::int64_t>(slot));
        };
        if (kind == "generate") controller.dispatch_batch_generate(requests, send);
        else controller.dispatch_batch_embedding(requests, send);
      } else if (kind == "control") {
        sent = array(controller.control_workers()).array();
      } else if (kind == "all") {
        sent = array(controller.all_workers()).array();
      } else throw std::runtime_error("unknown operation");
    } catch (const std::exception& e) { error = e.what(); }
    records.emplace_back(Value::Object{
        {"sent", Value(std::move(sent))}, {"error", Value(error)},
        {"requests", array(controller.dp_budget().total_requests())},
        {"tokens", array(controller.dp_budget().total_tokens())},
        {"reads", Value(static_cast<std::int64_t>(reads))},
        {"active", array(controller.all_workers())}});
  }
  return Value(std::move(records));
}
void smoke() {
  for (const auto text : {"", "random", " round_robin"}) {
    bool rejected = false;
    try { (void)parse_load_balance_method(text); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("invalid load-balance method accepted");
  }
  DPBudget budget(2);
  if (budget.dispatch(LoadBalanceMethod::ROUND_ROBIN)) throw std::runtime_error("invalid budget dispatch");
  DataParallelController controller(ParallelTopology(4, 2), LoadBalanceMethod::ROUND_ROBIN, false, {});
  const DataParallelController::RequestRouting normal{};
  auto health = normal;
  health.is_health_check = true;
  if (controller.dispatch(normal) != 0 || controller.dispatch(health) != 0 ||
      controller.dispatch(normal) != 1 || controller.control_workers() != std::vector<std::size_t>{0})
    throw std::runtime_error("health/user or control routing mismatch");
  std::cout << "data_parallel_controller_smoke: PASS\n";
}
}  // namespace

int main(int argc, char**) {
  try {
    if (argc == 1) { smoke(); return 0; }
    for (std::string line; std::getline(std::cin, line);)
      std::cout << http_json::serialize_json(run(json::parse(line))) << '\n';
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
