#pragma once

// JSON and string helpers shared by the quantization configs: dict.get on
// a checkpoint's quantization section, and Python's str methods.

#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid::quantization_detail {

using Object = json::Value::Object;

inline std::optional<json::Value> load_json(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) return std::nullopt;
  std::ostringstream text;
  text << input.rdbuf();
  return json::parse(text.str());
}

inline std::string upper(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return text;
}

inline std::string lower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return text;
}

// config.get(key): nullptr when missing (a JSON null is returned as is).
inline const json::Value* get(const json::Value& config, std::string_view key) {
  if (!config.is_object()) return nullptr;
  const auto& object = config.object();
  const auto found = object.find(key);
  return found == object.end() ? nullptr : &found->second;
}

inline const json::Value* get_non_null(const json::Value& config, std::string_view key) {
  const auto* value = get(config, key);
  return value && !value->is_null() ? value : nullptr;
}

inline std::optional<std::string> get_string(const json::Value& config, std::string_view key) {
  const auto* value = get_non_null(config, key);
  return value && value->is_string() ? std::optional<std::string>(value->string())
                                     : std::nullopt;
}

inline std::vector<std::string> string_list(const json::Value* value) {
  std::vector<std::string> result;
  if (value && value->is_array())
    for (const auto& item : value->array()) result.push_back(item.string());
  return result;
}

template <typename Mapping>
inline Mapping packed_mapping_of(const json::Value& config) {
  Mapping mapping;
  if (const auto* value = get_non_null(config, "packed_modules_mapping"))
    for (const auto& [name, shards] : value->object()) mapping[name] = string_list(&shards);
  return mapping;
}

inline std::string python_replace_all(std::string text, std::string_view from, std::string_view to) {
  if (from.empty()) return text;
  std::size_t position = 0;
  while ((position = text.find(from, position)) != std::string::npos) {
    text.replace(position, from.size(), to);
    position += to.size();
  }
  return text;
}

inline std::vector<std::string> split(std::string_view text, char separator) {
  std::vector<std::string> parts;
  std::size_t start = 0;
  while (true) {
    const auto end = text.find(separator, start);
    parts.emplace_back(text.substr(start, end - start));
    if (end == std::string_view::npos) return parts;
    start = end + 1;
  }
}

inline std::string last_part(std::string_view text) {
  const auto dot = text.rfind('.');
  return std::string(dot == std::string_view::npos ? text : text.substr(dot + 1));
}

inline std::string rstrip_dots(std::string_view text) {
  while (!text.empty() && text.back() == '.') text.remove_suffix(1);
  return std::string(text);
}

// Matches on dotted module-path boundaries.
inline bool module_path_match(std::string_view ignored_layer, std::string_view prefix_view) {
  const auto ignored = rstrip_dots(ignored_layer);
  const auto prefix = rstrip_dots(prefix_view);
  if (ignored == prefix) return true;
  if (prefix.starts_with(ignored + ".")) return true;
  return ("." + prefix + ".").find("." + ignored + ".") != std::string::npos;
}

}  // namespace qvac_grid::quantization_detail
