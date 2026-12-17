#include "qvac_grid/models/deepseek_v41/deepseek_v41_config.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_weight_mapping.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/model_loader/model_registry.h"

#include <iostream>

using namespace qvac_grid;
using V = json::Value;
int main() {
  for (std::string line; std::getline(std::cin, line);) {
    try {
      const auto input = json::parse(line);
      V result;
      const auto op = input.at("op").string();
      if (op == "config") {
        result = normalize_deepseek_v41_config(input.at("config"));
        if (input.at("defaults").boolean()) result = deepseek_v41_config_defaults(result);
      } else if (op == "route") {
        std::unordered_set<std::string> parameters;
        for (const auto& p : input.at("parameters").array()) parameters.insert(p.string());
        V::Array routes;
        for (const auto& name : input.at("names").array()) {
          const auto r = deepseek_v41_weight_route(name.string(),
              input.at("layers").integer(), input.at("experts").integer(),
              input.at("fuse").boolean(), parameters);
          routes.emplace_back(V::Object{{"parameter", V(r.parameter)},
              {"shard", V(r.shard)}, {"expert", V(r.expert)},
              {"pair_part", V(r.pair_part)}, {"skip", V(r.skip)}});
        }
        result = V(std::move(routes));
      } else if (op == "engram") {
        const auto layout = DeepseekV41EngramLayout::build(input.at("layers").integer(),
            input.at("ngram").integer(), input.at("heads").integer(), input.at("vocab").integer());
        V::Array bounds, shards;
        for (std::size_t i = 0; i < layout.column_bounds.size(); ++i) {
          V::Array row;
          for (const auto n : layout.column_bounds[i]) row.emplace_back(n);
          bounds.emplace_back(std::move(row));
          const auto tp = input.at("tp").integer();
          for (std::int64_t rank = 0; rank < tp; ++rank) {
            const auto [start, end] = layout.shard_range(i, layout.column_bounds[i].back(), rank, tp);
            shards.emplace_back(V::Array{V(start), V(end)});
          }
        }
        result = V(V::Object{{"bounds", V(std::move(bounds))}, {"shards", V(std::move(shards))}});
      } else if (op == "registry") {
        const auto registry = ModelRegistry::from_file(input.at("path").string());
        const auto& entry = registry.resolve({"DeepseekV41ForCausalLM"});
        result = V(entry.native_status == NativeModelStatus::Complete &&
                   entry.aot_manifest_id == "deepseek-v41-sm90-tp8-999a6fa3d" && entry.upstream_module == "sglang.srt.models.deepseek_v4");
      } else throw std::invalid_argument("unknown replay operation");
      std::cout << http_json::serialize_json(result) << '\n';
    } catch (const std::exception& e) {
      std::cout << http_json::serialize_json(V(V::Object{{"error", V(std::string(e.what()))}})) << '\n';
    }
  }
}
