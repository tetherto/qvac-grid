#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <iostream>

int main() {
  using namespace qvac_grid;
  for (std::string line; std::getline(std::cin, line);) {
    const auto input = json::parse(line);
    if (input.object().contains("sampler")) {
      json::Value::Array warnings;
      const auto* setting = &input.at("setting");
      std::optional<std::string> value;
      if (setting && !setting->is_null()) value = setting->string();
      const auto reason = dflash_selector_capture_reason(value, input.at("block").integer(),
          input.at("head").boolean(), input.at("supported").boolean(),
          [&](const std::string& message) { warnings.emplace_back(message); });
      json::Value::Object result;
      result["reason"] = json::Value(reason);
      result["warnings"] = json::Value(std::move(warnings));
      std::cout << http_json::serialize_json(json::Value(std::move(result))) << '\n';
      continue;
    }
    DFlashDraftGraphConfig config;
    config.capture_decode_cuda_graph = input.at("capture").boolean();
    config.platform_out_of_tree = input.at("out_of_tree").boolean();
    config.platform_graph_capture = input.at("graph_capture").boolean();
    config.single_rank_draft = input.object().contains("single_rank_draft") &&
        input.at("single_rank_draft").boolean();
    config.target_dp_enabled = input.at("dp").boolean();
    config.is_cuda = input.at("cuda").boolean();
    config.target_tp_rank = input.at("rank").integer();
    config.platform_name = "TestPlatform";
    json::Value::Array warnings;
    std::int64_t probes = 0;
    const bool capture = dflash_draft_graph_capture(config, [&] {
      ++probes; return input.at("memory").number();
    }, [&](const std::string& message) { warnings.emplace_back(message); });
    json::Value::Object result;
    result["capture"] = json::Value(capture);
    result["probes"] = json::Value(probes);
    result["warnings"] = json::Value(std::move(warnings));
    std::cout << http_json::serialize_json(json::Value(std::move(result))) << '\n';
  }
}
