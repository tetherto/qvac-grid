// Sidecar plans retain source metadata without allocating another index space.
#include "qvac_grid/mem_cache/unified_radix_cache.h"
#include "qvac_grid/utils/json.h"
#include <iostream>

using namespace qvac_grid;
using namespace qvac_grid::unified_cache;

HostIndices indices(const json::Value& value) {
  if (value.is_null()) return {};
  auto result = std::make_shared<std::vector<std::int64_t>>();
  for (const auto& i : value.array()) result->push_back(i.integer());
  return result;
}
PoolTransfer transfer(const json::Value& value) {
  PoolTransfer result{value.at("name").string(), indices(value.at("host")),
                      indices(value.at("device")), {}};
  if (!value.at("source").is_null()) result.indices_from_pool = value.at("source").string();
  if (!value.at("keys").is_null()) {
    result.keys.emplace();
    for (const auto& key : value.at("keys").array()) result.keys->push_back(key.string());
  }
  return result;
}
int main() {
  try {
    std::string line;
    while (std::getline(std::cin, line)) {
      const auto input = json::parse(line);
      CacheInitParams params; params.tree_components = {ComponentType::FULL};
      UnifiedRadixCache cache({}, params);
      for (const auto& spec : input.at("specs").array())
        cache.register_sidecar_pool({spec.at("name").string(), spec.at("source").string(),
                                     static_cast<PoolHitPolicy>(spec.at("policy").integer())});
      ComponentTransfers components;
      for (const auto& t : input.at("components").array())
        components[static_cast<ComponentType>(t.at("component").integer())].push_back(transfer(t));
      const auto result = cache.build_sidecar_transfers(
          input.at("backup").boolean() ? CacheTransferPhase::BACKUP_HOST : CacheTransferPhase::LOAD_BACK,
          transfer(input.at("kv")), components);
      std::cout << '[';
      bool first = true;
      for (const auto& t : result) {
        if (!first) std::cout << ',';
        first = false;
        if (t.host_indices || t.device_indices || t.nodes_to_load)
          throw std::runtime_error("sidecar plan unexpectedly owns indices or tree nodes");
        std::cout << '[' << json::quote_string(t.name) << ','
                  << json::quote_string(*t.indices_from_pool) << ','
                  << static_cast<int>(t.hit_policy) << ',';
        if (!t.keys) std::cout << "null";
        else {
          std::cout << '[';
          for (std::size_t i = 0; i < t.keys->size(); ++i) {
            if (i) std::cout << ',';
            std::cout << json::quote_string((*t.keys)[i]);
          }
          std::cout << ']';
        }
        std::cout << ']';
      }
      std::cout << "]\n";
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
