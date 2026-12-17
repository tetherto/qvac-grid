#include "qvac_grid/mem_cache/host_memory_budget.h"
#include "qvac_grid/utils/json.h"
#include <iostream>
#include <memory>
#include <vector>

using namespace qvac_grid;
using I = std::int64_t;
int main() {
  std::vector<std::unique_ptr<HostMemoryBudgetScope>> scopes;
  try {
    std::string line;
    while (std::getline(std::cin, line)) {
      const auto op = json::parse(line);
      const auto kind = op.at("op").string();
      std::string result = "null";
      int samples = 0;
      if (kind == "push") {
        const auto& b = op.at("budget").array();
        scopes.push_back(std::make_unique<HostMemoryBudgetScope>(HostMemoryBudget{b[0].integer(), b[1].integer()}));
      } else if (kind == "pop") {
        if (scopes.empty()) throw std::runtime_error("unbalanced replay scope");
        scopes.pop_back();
      } else if (kind == "preflight") {
        const auto& p = op.at("policy").array();
        const auto mode = p[1].string();
        const HostPagePolicy policy{p[0].integer(), mode == "off" ? HugepageMode::Off :
            mode == "prefer" ? HugepageMode::Prefer : HugepageMode::Required};
        std::vector<I> lengths;
        for (const auto& x : op.at("lengths").array()) lengths.push_back(x.integer());
        auto sampler = [&](bool auto_size) {
          if (auto_size != op.at("auto_size").boolean()) throw std::runtime_error("auto-size lost");
          ++samples;
          const auto& s = op.at("snapshot").array();
          return HostMemorySnapshot{s[0].integer(), s[1].integer(), s[2].integer()};
        };
        auto r = host_memory_preflight(lengths, policy, sampler, op.at("auto_size").boolean(), op.at("book").boolean());
        result = '[' + std::to_string(r.allocation_bytes) + ',' + std::to_string(r.available_bytes) + ']';
      } else throw std::runtime_error("unknown replay operation");
      const auto b = HostMemoryBudgetScope::current();
      std::cout << "{\"result\":" << result << ",\"budget\":";
      if (b) std::cout << '[' << b->plain << ',' << b->hugetlb << ']';
      else std::cout << "null";
      std::cout << ",\"samples\":" << samples << "}\n";
    }
    if (!scopes.empty()) throw std::runtime_error("unclosed replay scopes");
  } catch (const std::exception& e) {
    while (!scopes.empty()) scopes.pop_back();
    std::cerr << e.what() << '\n'; return 1;
  }
}
