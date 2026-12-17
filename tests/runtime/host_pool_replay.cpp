#include "qvac_grid/mem_cache/host_pool_group.h"
#include "qvac_grid/utils/json.h"
#include <iostream>
#include <sstream>

using namespace qvac_grid;
HostIndices read_indices(const json::Value& v) {
  if (v.is_null()) return {};
  auto r = std::make_shared<std::vector<std::int64_t>>();
  for (const auto& x : v.array()) r->push_back(x.integer());
  return r;
}
void write_indices(std::ostream& out, HostIndices x) {
  if (!x) { out << "null"; return; }
  out << '[';
  for (std::size_t i = 0; i < x->size(); ++i) out << (i ? "," : "") << x->at(i);
  out << ']';
}
int main() {
  std::unique_ptr<HostPoolGroup> group;
  std::vector<std::string> names, reclaims;
  std::map<std::string, HostIndices> held;
  std::vector<PoolTransfer> transfers;
  std::string line;
  try {
    while (std::getline(std::cin, line)) {
      auto op = json::parse(line);
      auto kind = op.at("op").string();
      std::ostringstream result;
      reclaims.clear();
      try {
        if (kind == "init") {
          group.reset(); names.clear(); held.clear(); transfers.clear();
          std::vector<PoolEntry> entries;
          for (const auto& p : op.at("pools").array()) {
            auto name = p.at("name").string(), mode = p.at("reclaim").string();
            names.push_back(name);
            std::function<void(std::int64_t)> reclaim;
            if (mode != "none") reclaim = [&, name, mode](std::int64_t n) {
              reclaims.push_back(name + ":" + std::to_string(n));
              if (mode == "throw") throw std::runtime_error("reclaim");
              auto it = held.find(name);
              if (it != held.end() && it->second) {
                group->free(it->second, name); it->second.reset();
              }
            };
            std::shared_ptr<HostKVCache> pool;
            if (p.object().contains("logical") && p.at("logical").boolean())
              pool = std::make_shared<LogicalHostPool>(p.at("size").integer(), p.at("page").integer());
            else
              pool = std::make_shared<HostKVCache>(p.at("size").integer(),
                  p.at("page").integer(), p.at("dcp").integer());
            entries.push_back({name, std::move(pool), p.at("anchor").boolean(), reclaim});
          }
          group = std::make_unique<HostPoolGroup>(std::move(entries)); result << "null";
        } else if (kind == "alloc") {
          auto x = group->alloc(op.at("n").integer(), op.at("pool").string());
          held[op.at("id").string()] = x; write_indices(result, x);
        } else if (kind == "free") {
          result << group->free(read_indices(op.at("indices")), op.at("pool").string());
        } else if (kind == "clear") {
          group->clear(); result << "null";
        } else if (kind == "resolve") {
          transfers.clear();
          for (const auto& t : op.at("transfers").array()) {
            std::optional<std::string> from;
            if (!t.at("from").is_null()) from = t.at("from").string();
            transfers.push_back({t.at("name").string(), read_indices(t.at("host")),
                                  read_indices(t.at("device")), from});
          }
          result << (group->resolve_host_transfers(transfers, read_indices(op.at("primary_device")),
                         read_indices(op.at("primary_host"))) ? "true" : "false");
        } else if (kind == "release") result << group->release_transfers(transfers);
        else throw std::runtime_error("unknown operation");
      } catch (const std::exception&) { result.str(""); result << "\"error\""; }
      std::cout << "{\"result\":" << result.str() << ",\"available\":[";
      for (std::size_t i = 0; i < names.size(); ++i)
        std::cout << (i ? "," : "") << group->available_size(names[i]);
      std::cout << "],\"transfers\":[";
      for (std::size_t i = 0; i < transfers.size(); ++i) {
        std::cout << (i ? "," : "") << "[";
        write_indices(std::cout, transfers[i].host_indices); std::cout << ',';
        write_indices(std::cout, transfers[i].device_indices); std::cout << ']';
      }
      std::cout << "],\"reclaims\":[";
      for (std::size_t i = 0; i < reclaims.size(); ++i)
        std::cout << (i ? "," : "") << json::quote_string(reclaims[i]);
      std::cout << "]}\n";
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
