#include "qvac_grid/mem_cache/host_registration.h"
#include "qvac_grid/utils/json.h"
#include <iostream>
#include <map>
#include <sstream>

using namespace qvac_grid;
int main() {
  try {
    std::string line;
    while (std::getline(std::cin, line)) {
      const auto c = json::parse(line);
      std::map<std::uintptr_t, int> failures;
      for (const auto& v : c.at("unregister_failures").array())
        failures[v.array()[0].integer()] = v.array()[1].integer();
      int call = 0;
      std::vector<std::string> calls;
      HostRegistration reg({
          [&](auto p, auto n) {
            calls.push_back("[\"register\"," + std::to_string(p) + ',' + std::to_string(n) + ']');
            return call++ == c.at("fail_register").integer() ? 1 : 0;
          },
          [&](auto p) {
            calls.push_back("[\"unregister\"," + std::to_string(p) + ']');
            if (failures[p] > 0) { --failures[p]; return 1; }
            return 0;
          }, {}});
      bool error = false;
      try {
        reg.register_ranges(host_registration_ranges(c.at("base").integer(), c.at("bytes").integer(),
            c.at("granularity").is_null() ? std::nullopt : std::optional<std::int64_t>(c.at("granularity").integer()),
            c.at("hugepage").integer(), c.at("limit").integer()));
      } catch (const std::exception&) { error = true; }
      std::ostringstream snapshots;
      for (int i = 0; i < 4; ++i) {
        if (i) { reg.close(); snapshots << ','; }
        snapshots << '[';
        bool first = true;
        for (const auto& r : reg.ranges()) {
          snapshots << (first ? "" : ",") << '[' << r.pointer << ',' << r.bytes << ']';
          first = false;
        }
        snapshots << ']';
      }
      std::cout << "{\"error\":" << (error ? "true" : "false") << ",\"snapshots\":[" << snapshots.str() << "],\"calls\":[";
      for (std::size_t i = 0; i < calls.size(); ++i) std::cout << (i ? "," : "") << calls[i];
      std::cout << "]}\n";
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
