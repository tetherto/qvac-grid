// Replays tools/upstream_reference/adaptive_spec_differential.py's cases
// through qvac_grid::AdaptiveSpeculativeParams and prints the harness trace;
// adaptive_spec_differential.py compares it with upstream's.
//
//   qvac_grid_adaptive_spec_replay cases_<seed>.txt
// Without arguments, runs the built-in checks (config validation, defaults).

#include "qvac_grid/speculative/adaptive_spec_params.h"

#include <cstdio>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using qvac_grid::AdaptiveSpeculativeParams;

std::vector<std::int64_t> integers(const std::string& text) {
  std::vector<std::int64_t> values;
  if (text == "-") return values;
  std::stringstream stream(text);
  std::string part;
  while (std::getline(stream, part, ',')) values.push_back(std::stoll(part));
  return values;
}

std::string join(const std::vector<std::int64_t>& values) {
  std::string text;
  for (std::size_t i = 0; i < values.size(); ++i) text += (i ? "," : "") + std::to_string(values[i]);
  return text;
}

std::string g(double value) {
  char buffer[64];
  std::snprintf(buffer, sizeof buffer, "%.17g", value);
  return buffer;
}

int replay(const char* path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error(std::string("cannot open ") + path);
  std::string line;
  std::unique_ptr<AdaptiveSpeculativeParams> params;
  std::string config, graph;
  std::int64_t initial = 0;
  while (std::getline(input, line)) {
    const auto space = line.find(' ');
    const std::string op = line.substr(0, space);
    const std::string rest = space == std::string::npos ? "" : line.substr(space + 1);
    if (op == "case") {
      params.reset();
      std::cout << "case " << rest;
    } else if (op == "config") {
      config = rest;
    } else if (op == "initial") {
      initial = std::stoll(rest);
    } else if (op == "graph_bs") {
      const auto parsed = config == "default"
          ? qvac_grid::load_adaptive_config()
          : qvac_grid::parse_adaptive_config(qvac_grid::json::parse(config));
      params = std::make_unique<AdaptiveSpeculativeParams>(initial, parsed);
      if (rest == "-") params->set_cuda_graph_bs(std::nullopt);
      else params->set_cuda_graph_bs(integers(rest));
      std::cout << " candidates " << join(params->candidate_steps()) << '\n';
    } else if (op == "route") {
      const auto bs = std::stoll(rest);
      std::cout << "route " << bs << ' ' << params->get_steps_for_batch(bs) << '\n';
    } else if (op == "graphbs") {
      const auto step = std::stoll(rest);
      const auto value = params->cuda_graph_bs_for_step(step);
      std::cout << "graphbs " << step << ' ' << (value ? join(*value) : "None") << '\n';
    } else if (op == "verify") {
      const auto split = rest.find(' ');
      const auto bs = std::stoll(rest.substr(0, split));
      const auto accepted = integers(rest.substr(split + 1));
      const auto changed = params->on_verify_complete(accepted, bs);
      const auto& slot = params->slot_for_batch(bs);
      std::cout << "verify " << bs << ' ' << (changed ? std::to_string(*changed) : "None") << ' '
                << slot.current_steps() << ' ' << g(slot.ema_accept_len()) << '\n';
    } else if (op != "end" && !op.empty()) {
      throw std::runtime_error("unknown replay op: " + op);
    }
  }
  return 0;
}

template <class F>
void expect_throw(F&& f, const std::string& needle) {
  try {
    f();
  } catch (const std::exception& error) {
    if (std::string(error.what()).find(needle) == std::string::npos)
      throw std::runtime_error("unexpected error: " + std::string(error.what()));
    return;
  }
  throw std::runtime_error("expected failure: " + needle);
}

int checks() {
  using namespace qvac_grid;
  if (resolve_candidate_steps_from_config() != std::vector<std::int64_t>{0, 1, 3, 5, 7})
    throw std::runtime_error("default candidate steps differ from the pin");
  expect_throw([] { (void)parse_adaptive_config(json::parse(R"({"ema_alpha":0.5})")); },
               "at least one integer-string BS key");
  expect_throw([] { (void)parse_adaptive_config(json::parse(R"({"1":{"candidate_steps":[]}})")); },
               "candidate_steps must be a list");
  expect_throw([] { (void)parse_adaptive_config(json::parse(R"({"1":{"candidate_steps":[-1]}})")); },
               "candidate_steps must be a list");
  if (adaptive_unsupported_reason("EAGLE", 1) || adaptive_unsupported_reason("EAGLE", 0))
    throw std::runtime_error("EAGLE topk 1 must support adaptive");
  if (adaptive_unsupported_reason("dspark", 1) !=
      std::optional<std::string>("speculative_algorithm=dspark (only EAGLE/EAGLE3 are supported)"))
    throw std::runtime_error("DSpark refusal differs from the pin");
  if (!adaptive_unsupported_reason("EAGLE", 4)) throw std::runtime_error("topk 4 must be refused");
  if (adaptive_unsupported_reason("EAGLE", 1, true) !=
      std::optional<std::string>("attention DP is not supported "
          "(adaptive tier decisions are not synchronized across DP ranks)"))
    throw std::runtime_error("attention-DP refusal differs from the pin");
  // Identical acceptance must choose differently when hardware costs change;
  // high acceptance must still respect the batch's captured candidate states.
  const auto config = parse_adaptive_config(json::parse(R"({
    "1":{"candidate_steps":[0,1,3]},
    "8":{"candidate_steps":[0,1]},
    "32":{"candidate_steps":[0]}
  })"));
  auto table = SpeculativeCostTable::from_json(json::parse(R"({
    "0":{"1":1,"8":1,"32":1},
    "1":{"1":1.1,"8":1.1},"3":{"1":1.4}
  })"));
  CostAdaptiveParams cost(1, config, table, {.ema_alpha=1, .probe_interval=3});
  cost.set_cuda_graph_bs(std::vector<std::int64_t>{1,8,32});
  if (cost.best_steps(1) != 1) throw std::runtime_error("neutral acceptance chose wrong cost state");
  const std::vector<std::int64_t> full{3}, rejected{0}, partial{2};
  cost.on_round_complete(full, 1, 3);
  if (cost.best_steps(1) != 3 || cost.best_steps(2) != 1 || cost.best_steps(32) != 0)
    throw std::runtime_error("cost policy crossed a batch slot or ignored acceptance");
  table.round_ms[3][1] = 10;
  cost.set_costs(table);
  if (cost.best_steps(1) != 1) throw std::runtime_error("cost policy ignored changed GPU costs");
  // The collected overlap round's width, rather than the latest launch's
  // width, determines whether each row contains a rejection.
  (void)cost.get_steps_for_batch(1);
  cost.on_round_complete(partial, 1, 3);
  if (std::abs(cost.acceptance() - 2.0/3.0) > 1e-12)
    throw std::runtime_error("cost policy lost the pending round's width");
  cost.on_round_complete(rejected, 1, 1);
  if (cost.get_steps_for_batch(1) != 0 || cost.get_steps_for_batch(1) != 0 ||
      cost.get_steps_for_batch(1) != 1)
    throw std::runtime_error("cost policy did not probe after drafting stopped");
  const auto package = json::parse(R"({"tables":[{
    "match":{"gpu_name":"test GPU","tp_size":2},
    "round_ms":{"0":{"1":1},"1":{"1":1.1}}
  }]})");
  const json::Value::Object runtime{{"gpu_name",json::Value(std::string("test GPU"))},
                                    {"tp_size",json::Value(std::int64_t{2})}};
  if (!select_speculative_cost_table(package, runtime) ||
      select_speculative_cost_table(package, {{"gpu_name",json::Value(std::string("other GPU"))}}))
    throw std::runtime_error("cost table selected an incompatible GPU");
  auto tables = package.at("tables").array();
  tables.push_back(tables.front());
  const json::Value ambiguous(json::Value::Object{{"tables",json::Value(std::move(tables))}});
  expect_throw([&] { (void)select_speculative_cost_table(ambiguous, runtime); },
               "two speculative cost tables");
  std::cout << "component=adaptive_spec_params\nstatus=pass\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return argc > 1 ? replay(argv[1]) : checks();
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
