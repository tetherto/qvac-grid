#include "qvac_grid/managers/cache_controller.h"
#include "qvac_grid/utils/json.h"
#include <iostream>
#include <sstream>

using namespace qvac_grid;
using I = std::int64_t;
HostIndices read_indices(const json::Value& v) {
  if (v.is_null()) return {};
  auto result = std::make_shared<std::vector<I>>();
  for (const auto& x : v.array()) result->push_back(x.integer());
  return result;
}
void write_indices(std::ostream& out, HostIndices v) {
  if (!v) { out << "null"; return; }
  out << '[';
  for (std::size_t i = 0; i < v->size(); ++i) out << (i ? "," : "") << v->at(i);
  out << ']';
}
PoolTransfer read_transfer(const json::Value& v) {
  PoolTransfer result{v.at("name").string(), read_indices(v.at("host")), read_indices(v.at("device")), {}};
  if (!v.at("from").is_null()) result.indices_from_pool = v.at("from").string();
  if (!v.at("keys").is_null()) {
    result.keys.emplace();
    for (const auto& k : v.at("keys").array()) result.keys->push_back(k.string());
  }
  result.hit_policy = static_cast<PoolHitPolicy>(v.at("policy").integer());
  return result;
}
void write_transfer(std::ostream& out, const PoolTransfer& t) {
  out << "{\"name\":" << json::quote_string(t.name) << ",\"host\":";
  write_indices(out, t.host_indices); out << ",\"device\":";
  write_indices(out, t.device_indices); out << ",\"from\":";
  out << (t.indices_from_pool ? json::quote_string(*t.indices_from_pool) : "null");
  out << ",\"policy\":" << static_cast<int>(t.hit_policy) << ",\"keys\":";
  if (!t.keys) out << "null";
  else {
    out << '[';
    for (std::size_t i = 0; i < t.keys->size(); ++i) out << (i ? "," : "") << json::quote_string(t.keys->at(i));
    out << ']';
  }
  out << '}';
}
void write_operation(std::ostream& out, const CacheOperation& op) {
  out << "{\"id\":" << op.id << ",\"priority\":" << op.priority << ",\"host\":";
  write_indices(out, op.host_indices); out << ",\"device\":"; write_indices(out, op.device_indices);
  out << ",\"nodes\":[";
  for (std::size_t i = 0; i < op.node_ids.size(); ++i) out << (i ? "," : "") << op.node_ids[i];
  out << "],\"transfers\":";
  if (!op.pool_transfers) out << "null";
  else {
    out << '[';
    for (std::size_t i = 0; i < op.pool_transfers->size(); ++i) {
      if (i) out << ',';
      write_transfer(out, op.pool_transfers->at(i));
    }
    out << ']';
  }
  out << '}';
}
struct Event final : CacheEvent {
  Event(int id, std::vector<std::string>& log) : id(id), log(log) {}
  int id;
  std::vector<std::string>& log;
  bool ready = true;
  void record() override { log.push_back("record:" + std::to_string(id)); ready = false; }
  void wait() override { log.push_back("wait:" + std::to_string(id)); }
  bool query() override { log.push_back("query:" + std::to_string(id)); return ready; }
  void synchronize() override { throw std::runtime_error("unexpected CPU synchronization"); }
};
int main() {
  std::map<std::string, CacheOperation::Ptr> operations;
  std::vector<std::string> log;
  std::vector<std::shared_ptr<Event>> events;
  std::unique_ptr<LayerDoneCounter> counter;
  std::string line;
  try {
    while (std::getline(std::cin, line)) {
      auto cmd = json::parse(line);
      auto kind = cmd.at("op").string();
      log.clear();
      std::ostringstream result;
      try {
        if (kind == "make") {
          std::optional<std::vector<PoolTransfer>> transfers;
          if (!cmd.at("transfers").is_null()) {
            transfers.emplace();
            for (const auto& t : cmd.at("transfers").array()) transfers->push_back(read_transfer(t));
          }
          std::optional<I> priority;
          if (!cmd.at("priority").is_null()) priority = cmd.at("priority").integer();
          auto op = std::make_shared<CacheOperation>(read_indices(cmd.at("host")),
              read_indices(cmd.at("device")), cmd.at("node").integer(), priority, std::move(transfers));
          operations[cmd.at("name").string()] = op; write_operation(result, *op);
        } else if (kind == "merge") {
          std::vector<CacheOperation::Ptr> ops;
          for (const auto& n : cmd.at("names").array()) ops.push_back(operations.at(n.string()));
          auto op = CacheOperation::merge_ops(ops);
          operations[cmd.at("name").string()] = op; write_operation(result, *op);
        } else if (kind == "source") {
          std::vector<PoolTransfer> transfers;
          for (const auto& t : cmd.at("transfers").array()) transfers.push_back(read_transfer(t));
          auto merged = merge_source_transfers(transfers, cmd.at("name").string());
          if (merged) write_transfer(result, *merged); else result << "null";
        } else if (kind == "init") {
          counter.reset(); events.clear();
          counter = std::make_unique<LayerDoneCounter>(cmd.at("layers").integer(), [&] {
            auto event = std::make_shared<Event>(events.size(), log); events.push_back(event); return event;
          }); result << "null";
        } else if (kind == "producer") result << counter->update_producer();
        else if (kind == "consumer") { counter->set_consumer(cmd.at("index").integer()); result << "null"; }
        else if (kind == "complete") {
          counter->event(cmd.at("index").integer()).complete(cmd.at("layer").integer()); result << "null";
        } else if (kind == "start") {
          counter->event(cmd.at("index").integer()).start_event()->record(); result << "null";
        } else if (kind == "wait") { counter->wait_until(cmd.at("layer").integer()); result << "null"; }
        else if (kind == "reset") { counter->reset(); result << "null"; }
        else if (kind == "ready") { events.at(cmd.at("event").integer())->ready = cmd.at("value").boolean(); result << "null"; }
        else throw std::runtime_error("unknown operation");
      } catch (const std::exception&) { result.str(""); result << "\"error\""; }
      std::cout << "{\"result\":" << result.str() << ",\"producer\":" << (counter ? counter->producer_index() : -1)
                << ",\"consumer\":" << (counter ? counter->consumer_index() : -1) << ",\"log\":[";
      for (std::size_t i = 0; i < log.size(); ++i) std::cout << (i ? "," : "") << json::quote_string(log[i]);
      std::cout << "]}\n";
    }
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
