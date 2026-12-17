#include "qvac_grid/parser/reasoning_parser.h"
#include "qvac_grid/function_call/function_call_parser.h"
#include <cstdint>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  if (size == 0) return 0;
  const auto control = data[0];
  const std::string_view text(reinterpret_cast<const char*>(data + 1), size - 1);
  const std::size_t width = 1 + (control % 32);
  const auto names = qvac_grid::reasoning_parser_names();
  auto reasoning = qvac_grid::make_reasoning_detector(names[control % names.size()], control & 1,
    control & 2, {}, control & 4);
  (void)reasoning->detect_and_parse(text);
  for (std::size_t at = 0; at < text.size(); at += width)
    (void)reasoning->parse_streaming_increment(text.substr(at, width));
  (void)reasoning->finish();
  const auto tools = qvac_grid::tool_call_parser_names();
  const auto* detector = qvac_grid::find_tool_call_detector(tools[control % tools.size()]);
  try {
    qvac_grid::FunctionTool tool;
    tool.name = "lookup";
    tool.function_schema_json = R"({"name":"lookup","parameters":{"type":"object","properties":{"arguments":{"type":"string"}}}})";
    const std::vector<qvac_grid::FunctionTool> schemas{tool};
    (void)detector->detect_and_parse(text, schemas);
    auto stream = detector->make_stream_parser(schemas);
    for (std::size_t at = 0; at < text.size(); at += width)
      (void)stream->parse_streaming_increment(text.substr(at, width));
    (void)stream->finish();
  } catch (const std::invalid_argument&) {
  } catch (const qvac_grid::json::ParseError&) {
  }
  return 0;
}
