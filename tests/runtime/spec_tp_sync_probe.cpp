#include "qvac_grid/speculative/spec_tp_sync.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <iostream>

int main() {
  using namespace qvac_grid;
  for (std::string line; std::getline(std::cin, line);) {
    json::Value::Object result;
    try {
      const auto policy = json::parse(line).string();
      // Even malformed policies must reach the TP1 constructor.
      SpecTpSync single_rank(nullptr, policy);
      json::Value::Array sites;
      for (auto site : parse_spec_tp_sync(policy)) sites.emplace_back(static_cast<std::int64_t>(site));
      at::Tensor undefined;
      for (int id = 1; id <= 17; ++id) {
        const auto site = static_cast<SpecTpSyncSite>(id);
        if (single_rank.enabled(site)) throw std::logic_error("TP1 sync enabled");
        single_rank.sync(site, undefined);
      }
      result["sites"] = json::Value(std::move(sites));
    } catch (const std::exception&) { result["error"] = json::Value(true); }
    std::cout << http_json::serialize_json(json::Value(std::move(result))) << '\n';
  }
}
