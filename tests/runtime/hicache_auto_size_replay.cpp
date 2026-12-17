#include "qvac_grid/mem_cache/hicache_auto_size.h"
#include "qvac_grid/mem_cache/host_memory.h"
#include "qvac_grid/utils/json.h"
#include <algorithm>
#include <iomanip>
#include <iostream>

using namespace qvac_grid;
using I = std::int64_t;
HiCachePoolByteView view(const json::Value& v) {
  HiCachePoolByteView result{v.at("bytes").integer(), {}};
  for (const auto& child : v.at("views").array()) result.views.push_back(view(child));
  return result;
}
void budget() {
  auto b = HostMemoryBudgetScope::current();
  if (b) std::cout << '[' << b->plain << ',' << b->hugetlb << ']';
  else std::cout << "null";
}
int main() {
  std::cout << std::setprecision(17);
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      const auto op = json::parse(line);
      if (op.at("kind").string() == "discovery") {
        const auto root = op.at("root").string();
        const auto kind = op.at("method").string();
        std::optional<I> result;
        try {
          if (kind == "memory") result = cgroup_memory_headroom_bytes(root);
          else if (kind == "available") result = available_host_memory_bytes(op.at("fallback").boolean(), root);
          else if (kind == "hugetlb") result = cgroup_hugetlb_headroom_bytes(op.at("page").integer(), root);
          else if (kind == "free") result = hugetlb_pool_free_bytes(
              {op.at("page").integer(), HugepageMode::Prefer}, root, op.at("sysfs").string());
          else throw std::invalid_argument("Unknown discovery method");
          std::cout << "{\"result\":";
          if (result) std::cout << *result; else std::cout << "null";
          std::cout << "}\n";
        } catch (const std::invalid_argument&) { std::cout << "{\"error\":\"value\"}\n"; }
          catch (const std::exception&) { std::cout << "{\"error\":\"runtime\"}\n"; }
        continue;
      }
      HostMemoryBudgetScope outer(HostMemoryBudget{123, 456});
      const auto& p = op.at("policy").array();
      const auto mode = p[1].string();
      HostPagePolicy policy{p[0].integer(), mode == "off" ? HugepageMode::Off :
          mode == "prefer" ? HugepageMode::Prefer : HugepageMode::Required};
      auto ratio = op.at("ratio").number();
      const auto fraction = op.at("fraction").is_null() ? std::optional<double>{} : op.at("fraction").number();
      int estimates = 0, samples = 0, collectives = 0;
      I bytes = -1;
      double reduced_input = -1;
      auto estimate = [&] {
        ++estimates;
        std::vector<HiCacheDraftByteView> drafts;
        for (const auto& d : op.at("drafts").array())
          drafts.push_back({view(d.at("pool")), d.at("target").integer(), d.at("capacity").integer()});
        bytes = estimate_hicache_bytes(view(op.at("kv")), op.at("recurrent").integer(), drafts);
        return bytes;
      };
      auto sample = [&](bool automatic) {
        if (!automatic) throw std::runtime_error("automatic sampling lost");
        ++samples;
        const auto& s = op.at("snapshot").array();
        return HostMemorySnapshot{s[0].integer(), s[1].integer(), s[2].integer()};
      };
      std::function<double(double)> reduce;
      if (!op.at("reduce").is_null()) reduce = [&](double value) {
        ++collectives; reduced_input = value;
        return std::min(value, op.at("reduce").number());
      };
      bool failed = false;
      std::optional<HostMemoryBudget> inside;
      std::optional<HostMemoryPreflight> flight;
      try {
        AutoSizeHiCache scope(op.at("enabled").boolean(), fraction, ratio, estimate, policy, sample, reduce);
        inside = HostMemoryBudgetScope::current();
        std::vector<I> lengths;
        for (const auto& n : op.at("book").array()) lengths.push_back(n.integer());
        flight = host_memory_preflight(lengths, policy);
      } catch (const std::exception&) { failed = true; }
      std::cout << "{\"failed\":" << (failed ? "true" : "false") << ",\"ratio\":" << ratio
                << ",\"bytes\":" << bytes << ",\"estimates\":" << estimates << ",\"samples\":" << samples
                << ",\"collectives\":" << collectives << ",\"reduce_input\":" << reduced_input << ",\"inside\":";
      if (inside) std::cout << '[' << inside->plain << ',' << inside->hugetlb << ']'; else std::cout << "null";
      std::cout << ",\"flight\":";
      if (flight) std::cout << '[' << flight->allocation_bytes << ',' << flight->available_bytes << ']';
      else std::cout << "null";
      std::cout << ",\"after\":"; budget(); std::cout << "}\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  }
}
