#include "qvac_grid/function_call/json_schema_constraint.h"
#include <iostream>

using namespace qvac_grid;
using namespace qvac_grid::http_json;
std::string jquote(std::string_view text) { return "\"" + json_escape(text) + "\""; }
std::string replay(std::string_view line) {
  const auto input = json::parse(line);
  std::vector<FunctionTool> tools;
  for (const auto raw : raw_json_array(*raw_json_member(line, "tools"))) {
    FunctionTool tool;
    tool.function_schema_json = std::string(*raw_json_member(raw, "function"));
    tool.name = json::parse(tool.function_schema_json).at("name").string();
    tools.push_back(std::move(tool));
  }
  ToolCallConstraint constraint{tools, input.at("choice").string() == "required"
      ? ToolChoice::Required : ToolChoice::Named, input.at("named").string(), input.at("parallel").boolean()};
  try { return "{\"schema\":" + jquote(tool_call_json_schema(constraint)) + '}'; }
  catch (const std::exception &e) { return "{\"error\":" + jquote(e.what()) + '}'; }
}
int main(int argc, char **) {
  if (argc > 1) {
    for (std::string line; std::getline(std::cin, line);) std::cout << replay(line) << '\n';
    return 0;
  }
  const auto actual = json::parse(replay(R"({"tools":[{"function":{"name":"weather"}}],"choice":"required","named":"","parallel":false})"));
  const auto schema = json::parse(actual.at("schema").string());
  if (schema.at("maxItems").integer() != 1 || schema.at("minItems").integer() != 1 ||
      schema.at("items").at("anyOf").array().size() != 1)
    throw std::runtime_error("required JSON tool-call constraint regression");
  std::cout << "JSON array tools smoke passed\n";
}
