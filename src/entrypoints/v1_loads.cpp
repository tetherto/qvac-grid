#include "qvac_grid/entrypoints/v1_loads.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/model_executor/generation_runtime.h"
#include "qvac_grid/entrypoints/server_args.h"
#include <algorithm>
#include <charconv>
#include <ctime>
#include <iomanip>
#include <sstream>

namespace qvac_grid {
LoadsResponse get_loads_response(std::span<const LoadSnapshot> loads,
    std::size_t num_accelerators, std::optional<std::int64_t> dp_rank,
    std::string_view include, std::string_view format) {
  std::set<std::string> sections;
  while (!include.empty()) {
    const auto end = std::min(include.find(','), include.size());
    std::string part(include.substr(0, end));
    const auto begin = part.find_first_not_of(" \t\r\n");
    part = begin == std::string::npos ? "" : part.substr(begin, part.find_last_not_of(" \t\r\n") - begin + 1);
    sections.insert(std::move(part));
    if (end == include.size()) break;
    include.remove_prefix(end + 1);
    if (include.empty()) sections.insert("");
  }
  json::Value::Array values;
  std::string accelerator;
  if (!loads.empty()) accelerator = loads.front().accelerator;
  try {
    for (const auto& load : loads) {
      if (dp_rank && load.dp_rank != *dp_rank) continue;
      values.push_back(load.to_dict(sections));
      if (accelerator.empty()) accelerator = load.accelerator;
    }
  } catch (const std::invalid_argument& error) {
    // An invalid query is a 400 in the legacy ErrorResponse envelope.
    return {400, "{\"object\":\"error\",\"message\":" + json::quote_string(error.what()) +
        ",\"type\":\"400\",\"param\":null,\"code\":400}"};
  }
  if (format == "prometheus") {
    std::map<std::string, std::vector<std::pair<std::int64_t, json::Value>>> samples;
    for (const auto& value : values) {
      const auto rank = value.at("dp_rank").integer();
      for (const auto& [key, field] : value.object()) {
        if (key == "dp_rank") continue;
        if (field.is_number()) samples["sglang_" + key].emplace_back(rank, field);
        else if (field.is_object()) {
          const auto prefix = key == "speculative" ? "spec" : key == "disaggregation" ? "disagg" : key;
          for (const auto& [subkey, subfield] : field.object())
            if (subfield.is_number()) samples["sglang_" + prefix + "_" + subkey].emplace_back(rank, subfield);
        }
      }
    }
    std::string text;
    for (const auto& [name, rows] : samples) {
      text += "# TYPE " + name + " gauge\n";
      for (const auto& [rank, value] : rows)
        text += name + "{dp_rank=\"" + std::to_string(rank) + "\"} " + http_json::serialize_json(value) + "\n";
    }
    if (text.empty()) text = "\n";
    return {200, std::move(text), "text/plain; version=0.0.4; charset=utf-8"};
  }
  const auto now = std::chrono::system_clock::now();
  const auto seconds = std::chrono::system_clock::to_time_t(now);
  std::tm utc{};
  ::gmtime_r(&seconds, &utc);
  const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count() % 1000000;
  std::ostringstream timestamp;
  timestamp << std::put_time(&utc, "%Y-%m-%dT%H:%M:%S") << '.' << std::setw(6)
            << std::setfill('0') << micros << "+00:00";
  return {200, "{\"timestamp\":" + json::quote_string(timestamp.str()) +
      ",\"version\":\"qvac-grid\",\"accelerator\":" +
      (accelerator.empty() ? "null" : json::quote_string(accelerator)) +
      ",\"num_accelerators\":" + std::to_string(num_accelerators) +
      ",\"loads\":" + http_json::serialize_json(json::Value(std::move(values))) + "}"};
}

LoadsResponse serve_get_loads(const GenerationRuntime& runtime, const ServerArgs& args,
    std::string_view query) {
  const auto decode = [](std::string_view value) {
    const auto hex = [](char c) {
      return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10
          : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
    };
    std::string result;
    for (std::size_t i = 0; i < value.size(); ++i) {
      if (value[i] == '%' && i + 2 < value.size() && hex(value[i + 1]) >= 0 && hex(value[i + 2]) >= 0) {
        result += static_cast<char>((hex(value[i + 1]) << 4) | hex(value[i + 2])); i += 2;
      } else result += value[i] == '+' ? ' ' : value[i];
    }
    return result;
  };
  std::map<std::string, std::string> params;
  while (!query.empty()) {
    const auto end = std::min(query.find('&'), query.size());
    const auto pair = query.substr(0, end);
    const auto equal = pair.find('=');
    params[decode(pair.substr(0, equal))] = equal == pair.npos ? "" : decode(pair.substr(equal + 1));
    if (end == query.size()) break;
    query.remove_prefix(end + 1);
  }
  std::optional<std::int64_t> rank;
  if (const auto it = params.find("dp_rank"); it != params.end()) {
    std::string_view value = it->second;
    const auto begin = value.find_first_not_of(" \t\r\n");
    if (begin != value.npos) value = value.substr(begin, value.find_last_not_of(" \t\r\n") - begin + 1);
    if (value.starts_with('+')) value.remove_prefix(1);
    std::int64_t parsed = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error != std::errc{} || end != value.data() + value.size())
      return {400, "{\"detail\":\"dp_rank must be an integer\"}"};
    rank = parsed;
  }
  const auto loads = runtime.get_loads();
  // The accelerators behind one DP rank.
  const auto accelerators = args.tp_size * args.pp_size / std::max<std::size_t>(args.attn_dp_size, 1);
  return get_loads_response(loads, accelerators, rank, params["include"], params["format"]);
}
} // namespace qvac_grid
