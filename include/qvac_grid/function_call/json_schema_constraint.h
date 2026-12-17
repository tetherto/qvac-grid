#pragma once

// JSON schema constraints for tool calls. Required/named calls without a model
// parser use JSON arrays; this is a request format, not a CLI parser name.
#include "qvac_grid/function_call/base_format_detector.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/utils/python_json.h"

namespace qvac_grid {

inline std::string json_tool_schema(const FunctionTool &tool) {
  using namespace http_json;
  auto parameters = raw_json_member(tool.function_schema_json, "parameters");
  const std::string schema = parameters && json_truthy(json::parse(*parameters))
      ? std::string(*parameters) : R"({"type":"object","properties":{}})";
  return R"({"properties":{"name":{"type":"string","enum":[")" +
      json_escape(tool.name) + R"("]},"parameters":)" + schema +
      R"(},"required":["name","parameters"]})";
}

inline std::string tool_call_json_schema(const ToolCallConstraint &constraint) {
  using namespace http_json;
  std::string items;
  if (constraint.tool_choice == ToolChoice::Named) {
    for (const auto &tool : constraint.tools)
      if (tool.name == constraint.named_tool) { items = json_tool_schema(tool); break; }
    if (items.empty()) throw std::invalid_argument("named tool_choice does not match a supplied tool");
  } else {
    items = R"({"type":"object","anyOf":[)";
    for (const auto &tool : constraint.tools) {
      if (items.back() != '[') items += ',';
      items += json_tool_schema(tool);
    }
    items += "]}";
  }
  std::string schema = R"({"type":"array","minItems":1,"items":)" + items;
  if (!constraint.parallel_tool_calls) schema += R"(,"maxItems":1)";
  // Definitions are merged only in the required branch.
  if (constraint.tool_choice != ToolChoice::Named) {
    std::vector<std::pair<std::string, std::string>> definitions;
    for (const auto &tool : constraint.tools) {
      const auto parameters = raw_json_member(tool.function_schema_json, "parameters");
      if (!parameters || json::parse(*parameters).is_null()) continue;
      const auto defs = raw_json_member(*parameters, "$defs");
      if (!defs) continue;
      for (const auto &member : detail::PythonJsonRoundTrip::object_members(*defs)) {
        const std::string value = member.is_string
            ? "\"" + json_escape(member.value) + "\"" : member.value;
        auto previous = std::find_if(definitions.begin(), definitions.end(),
            [&](const auto &entry) { return entry.first == member.key; });
        if (previous == definitions.end()) definitions.emplace_back(member.key, value);
        else if (serialize_json(json::parse(previous->second)) != serialize_json(json::parse(value)))
          throw std::invalid_argument("Tool definition '" + member.key +
              "' has multiple schemas, which is not supported.");
      }
    }
    if (!definitions.empty()) {
      schema += R"(,"$defs":{)";
      for (const auto &[key, value] : definitions) {
        if (schema.back() != '{') schema += ',';
        schema += "\"" + json_escape(key) + "\":" + value;
      }
      schema += '}';
    }
  }
  return detail::PythonJsonRoundTrip::normalize(schema + '}');
}

}  // namespace qvac_grid
