// The glm45 and glm47 tool-call parsers: one-shot and streaming parses of
// GLM tool-call outputs (typed arguments, several calls, chunk splits,
// malformed and partial calls), the strict structural tag and the
// full-assistant grammar. With --probe it answers JSON-line requests for
// tools/upstream_reference/glm_tool_call_differential.py.

#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/function_call/function_call_parser.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qvac_grid;
using namespace qvac_grid::http_json;

namespace {

int failures = 0;

void check(bool condition, const std::string &what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

void check_eq(const std::string &actual, const std::string &expected, const std::string &what) {
  if (actual != expected) {
    std::cerr << "FAIL: " << what << "\n  expected: " << expected << "\n  actual:   " << actual << '\n';
    ++failures;
  }
}

std::string jstr(std::string_view text) { return json::quote_string(text); }

// OpenAI tool objects as the request carries them.
std::vector<FunctionTool> tools_of(std::string_view raw_tools) {
  std::vector<FunctionTool> tools;
  for (const auto raw : raw_json_array(raw_tools)) {
    FunctionTool tool;
    tool.function_schema_json = std::string(*raw_json_member(raw, "function"));
    const json::Value function = json::parse(tool.function_schema_json);
    tool.name = function.at("name").string();
    if (const auto found = function.object().find("strict");
        found != function.object().end() && found->second.is_boolean())
      tool.strict = found->second.boolean();
    tools.push_back(std::move(tool));
  }
  return tools;
}

const BaseFormatDetector &detector(std::string_view name) {
  const BaseFormatDetector *found = find_tool_call_detector(name);
  if (found == nullptr) throw std::runtime_error("no tool-call parser " + std::string(name));
  return *found;
}

std::string calls_json(const std::vector<ParsedToolCall> &calls) {
  std::string out = "[";
  for (const auto &call : calls)
    out += (out.size() > 1 ? "," : "") + ("[" + jstr(call.name) + "," + jstr(call.arguments_json) + "]");
  return out + "]";
}

std::string delta_json(const ParsedToolStreamDelta &delta) {
  std::string out = "{\"content\":" + jstr(delta.content) + ",\"calls\":[";
  bool first = true;
  for (const auto &call : delta.tool_calls) {
    out += (first ? "" : ",") + ("[" + std::to_string(call.index) + "," +
                                 (call.name ? jstr(*call.name) : std::string("null")) + "," +
                                 jstr(call.arguments) + "]");
    first = false;
  }
  return out + "]}";
}

// A stream reassembled the way a client does: content concatenated, each
// call's name and argument deltas joined by index.
struct Reassembled {
  std::string content;
  std::vector<ParsedToolCall> calls;
  int names = 0;
};

Reassembled stream(std::string_view parser, std::string_view raw_tools, const std::vector<std::string> &chunks) {
  auto stream_parser = detector(parser).make_stream_parser(tools_of(raw_tools));
  Reassembled result;
  const auto absorb = [&](const ParsedToolStreamDelta &delta) {
    result.content += delta.content;
    for (const auto &call : delta.tool_calls) {
      if (result.calls.size() <= call.index) result.calls.resize(call.index + 1);
      if (call.name) {
        result.calls[call.index].name = *call.name;
        ++result.names;
      }
      result.calls[call.index].arguments_json += call.arguments;
    }
  };
  for (const auto &chunk : chunks) absorb(stream_parser->parse_streaming_increment(chunk));
  absorb(stream_parser->finish());
  return result;
}

std::vector<std::string> split_every(std::string_view text, std::size_t size) {
  std::vector<std::string> chunks;
  for (std::size_t at = 0; at < text.size(); at += size) chunks.emplace_back(text.substr(at, size));
  return chunks;
}

ToolChoice choice_of(const std::string &name) {
  if (name == "required") return ToolChoice::Required;
  if (name == "named") return ToolChoice::Named;
  if (name == "none") return ToolChoice::None;
  return ToolChoice::Auto;
}

std::string probe(std::string_view line) {
  const json::Value request = json::parse(line);
  const std::string op = request.at("op").string();
  const BaseFormatDetector &format = detector(request.at("parser").string());
  const std::string raw_tools(raw_json_member(line, "tools").value_or("[]"));
  const auto tools = tools_of(raw_tools);
  try {
    if (op == "parse") {
      const auto parsed = format.detect_and_parse(request.at("text").string(), tools);
      return "{\"content\":" + jstr(parsed.content) + ",\"calls\":" + calls_json(parsed.tool_calls) + "}";
    }
    if (op == "stream") {
      auto stream_parser = format.make_stream_parser(tools);
      std::string out = "{\"deltas\":[";
      bool first = true;
      for (const auto &chunk : request.at("chunks").array()) {
        out += (first ? "" : ",") + delta_json(stream_parser->parse_streaming_increment(chunk.string()));
        first = false;
      }
      return out + "],\"finish\":" + delta_json(stream_parser->finish()) + "}";
    }
    ToolCallConstraint constraint;
    constraint.tools = tools;
    constraint.tool_choice = choice_of(request.at("choice").string());
    const std::string named = request.object().count("named") ? request.at("named").string() : "";
    constraint.named_tool = named;
    constraint.parallel_tool_calls = request.at("parallel").boolean();
    if (op == "grammar") {
      if (!format.uses_full_assistant_grammar(constraint)) return "{\"applies\":false}";
      return "{\"applies\":true,\"grammar\":" +
             jstr(format.full_assistant_grammar(constraint, request.at("thinking").boolean())) + "}";
    }
    if (op == "tag") {
      if (request.object().count("reasoning_tokens"))
        for (const auto &token : request.at("reasoning_tokens").array())
          constraint.reasoning_tokens.push_back(token.string());
      return "{\"tag\":" + jstr(format.structure_constraint(constraint)) + "}";
    }
    throw std::runtime_error("unknown op " + op);
  } catch (const std::exception &error) {
    return "{\"error\":" + jstr(error.what()) + "}";
  }
}

constexpr std::string_view kWeatherTools = R"([
  {"type":"function","function":{"name":"get_weather","description":"Current weather",
   "parameters":{"type":"object","properties":{
     "city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"},
     "lat":{"type":"number"},"tags":{"type":"array","items":{"type":"string"}},
     "options":{"type":"object"}},"required":["city"]}}},
  {"type":"function","function":{"name":"search","parameters":{"type":"object",
   "properties":{"query":{"type":"string"},"limit":{"type":"integer"}}}}}])";

void glm47_one_shot() {
  const auto tools = tools_of(kWeatherTools);
  const auto &glm47 = detector("glm47");
  // The shape GLM-5.3 emits after its reasoning block.
  const std::string text =
      "I'll check the weather first.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>"
      "<arg_key>days</arg_key><arg_value>3</arg_value><arg_key>metric</arg_key><arg_value>true</arg_value>"
      "<arg_key>lat</arg_key><arg_value>48.85</arg_value><arg_key>tags</arg_key><arg_value>[\"rain\", \"wind\"]"
      "</arg_value><arg_key>options</arg_key><arg_value>{\"units\": \"si\"}</arg_value></tool_call>"
      "<tool_call>search<arg_key>query</arg_key><arg_value>Paris events</arg_value><arg_key>limit</arg_key>"
      "<arg_value>5</arg_value></tool_call>";
  const auto parsed = glm47.detect_and_parse(text, tools);
  check_eq(parsed.content, "I'll check the weather first.", "glm47 normal text");
  check_eq(calls_json(parsed.tool_calls),
           R"([["get_weather","{\"city\": \"Paris\", \"days\": 3, \"metric\": true, \"lat\": 48.85, \"tags\": [\"rain\", \"wind\"], \"options\": {\"units\": \"si\"}}"],["search","{\"query\": \"Paris events\", \"limit\": 5}"]])",
           "glm47 typed arguments of two calls");

  // A string-typed value that looks like a number stays a string; an
  // undeclared tool is dropped; text without the opening tag is untouched.
  const auto typed = glm47.detect_and_parse(
      "<tool_call>search<arg_key>query</arg_key><arg_value>2024</arg_value></tool_call>"
      "<tool_call>unknown<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>",
      tools);
  check_eq(calls_json(typed.tool_calls), R"([["search","{\"query\": \"2024\"}"]])", "glm47 string typing");
  check_eq(glm47.detect_and_parse("  plain answer  ", tools).content, "  plain answer  ", "glm47 plain text");

  // An unclosed call is not a call.
  const auto partial =
      glm47.detect_and_parse("Let me look.<tool_call>search<arg_key>query</arg_key><arg_value>x", tools);
  check(partial.tool_calls.empty(), "glm47 unclosed call");
  check_eq(partial.content, "Let me look.<tool_call>search<arg_key>query</arg_key><arg_value>x",
           "glm47 unclosed call text");
  // A call without arguments.
  check_eq(calls_json(glm47.detect_and_parse("<tool_call>search</tool_call>", tools).tool_calls),
           R"([["search","{}"]])", "glm47 call without arguments");
}

void glm47_streaming() {
  const std::string text =
      "Checking.<tool_call>get_weather<arg_key>city</arg_key><arg_value>São Paulo \"centro\"</arg_value>"
      "<arg_key>days</arg_key><arg_value>2</arg_value></tool_call><tool_call>search<arg_key>query</arg_key>"
      "<arg_value>news</arg_value></tool_call>";
  const auto expected = detector("glm47").detect_and_parse(text, tools_of(kWeatherTools));
  for (const std::size_t size : {1, 2, 3, 5, 7, 11, 64}) {
    const auto streamed = stream("glm47", kWeatherTools, split_every(text, size));
    const std::string label = "glm47 stream chunk " + std::to_string(size);
    check_eq(streamed.content, "Checking.", label + " content");
    check_eq(calls_json(streamed.calls), calls_json(expected.tool_calls), label + " calls");
    check(streamed.names == 2, label + " one name per call");
  }
  // One increment releases at most one call; the rest waits for the next.
  const auto whole = stream("glm47", kWeatherTools, {text});
  check_eq(calls_json(whole.calls), calls_json({expected.tool_calls.front()}), "glm47 one call per increment");
  // A partial opening tag is held back, then released as text.
  const auto held = stream("glm47", kWeatherTools, {"a <tool", "_cal", "x b"});
  check_eq(held.content, "a <tool_calx b", "glm47 partial tag released");
  check(held.calls.empty(), "glm47 partial tag is no call");
}

void glm45_parsing() {
  const auto tools = tools_of(kWeatherTools);
  const std::string text =
      "Sure.\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Rome</arg_value>\n"
      "<arg_key>days</arg_key>\n<arg_value>4</arg_value>\n</tool_call>\n<tool_call>search\n"
      "<arg_key>query</arg_key>\n<arg_value>pizza</arg_value>\n</tool_call>";
  for (const char *name : {"glm45", "glm"}) {
    const auto parsed = detector(name).detect_and_parse(text, tools);
    check_eq(parsed.content, "Sure.", std::string(name) + " normal text");
    check_eq(calls_json(parsed.tool_calls),
             R"([["get_weather","{\"city\": \"Rome\", \"days\": 4}"],["search","{\"query\": \"pizza\"}"]])",
             std::string(name) + " calls");
  }
  for (const std::size_t size : {1, 4, 9, 33}) {
    const auto streamed = stream("glm45", kWeatherTools, split_every(text, size));
    const std::string label = "glm45 stream chunk " + std::to_string(size);
    check_eq(calls_json(streamed.calls),
             R"([["get_weather","{\"city\": \"Rome\", \"days\": 4}"],["search","{\"query\": \"pizza\"}"]])",
             label + " calls");
    check(streamed.names == 2, label + " names");
  }
}

void constraints() {
  const auto &glm47 = detector("glm47");
  const auto &glm45 = detector("glm45");
  check(!glm45.supports_structural_tag(), "glm45 has no structural tag");
  check(glm47.supports_structural_tag(), "glm47 has a structural tag");
  const auto tools = tools_of(kWeatherTools);
  ToolCallConstraint constraint;
  constraint.tools = tools;
  constraint.tool_choice = ToolChoice::Required;
  check(glm47.uses_full_assistant_grammar(constraint), "non-strict tools use the full-assistant grammar");
  check(!glm45.uses_full_assistant_grammar(constraint), "glm45 has no full-assistant grammar");
  const std::string grammar = glm47.full_assistant_grammar(constraint, true);
  check(grammar.starts_with("root ::= assistant_turn\nassistant_turn ::= thinking_block text_block tool_call_blocks\n"
                            "thinking_block ::= thinking_block_content \"</think>\""),
        "grammar opens in reasoning");
  check(grammar.find("tool_call_blocks ::= (  tool_call_unit )+") != std::string::npos, "required needs a call");
  check(grammar.find("\"<arg_key>days</arg_key>\"  \"<arg_value>\" (basic_number) \"</arg_value>\"") !=
            std::string::npos,
        "integer argument value rule");
  check(glm47.full_assistant_grammar(constraint, false).find("thinking_block ::= \"\"") != std::string::npos,
        "grammar without reasoning");

  const auto strict = tools_of(R"([{"type":"function","function":{"name":"f","strict":true,
      "parameters":{"type":"object","properties":{"a":{"type":"string"}}}}}])");
  constraint.tools = strict;
  check(!glm47.uses_full_assistant_grammar(constraint), "strict tools use the structural tag");
  check_eq(glm47.structure_constraint(constraint),
           R"({"type":"structural_tag","format":{"type":"triggered_tags","triggers":["<tool_call>"],"tags":[{"type":"tag","begin":"<tool_call>f","content":{"type":"json_schema","json_schema":{"type":"object","properties":{"a":{"type":"string"}}},"style":"glm_xml","any_order":false,"max_whitespace_cnt":null},"end":"</tool_call>"}],"at_least_one":true,"stop_after_first":false,"excludes":["<think>","</think>","</tool_call>","<arg_key>","</arg_key>","<arg_value>","</arg_value>"]}})",
           "glm47 strict structural tag");
}

// Raw GLM-5.3-Flash completions (greedy, served with --tool-call-parser none)
// for the requests' tools, with the parse the reference detector gives them.
constexpr std::string_view kRealTools = R"([
  {"type":"function","function":{"name":"get_weather","description":"Get the current weather in a city.",
   "parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"}},
                 "required":["city"]}}},
  {"type":"function","function":{"name":"get_time","description":"Get the current local time in a city.",
   "parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"}},
                 "required":["city"]}}},
  {"type":"function","function":{"name":"get_forecast","description":"Get a multi-day weather forecast.",
   "parameters":{"type":"object","properties":{"city":{"type":"string"},
     "days":{"type":"integer","description":"Number of days, 1 to 10"},
     "units":{"type":"string","enum":["celsius","fahrenheit"]},"include_hourly":{"type":"boolean"},
     "fields":{"type":"array","items":{"type":"string"},
               "description":"Fields to return, e.g. temperature, wind, humidity"}},
     "required":["city","days","units","include_hourly","fields"]}}}])";

struct RealOutput {
  std::string_view what;
  std::string_view raw;
  std::string_view content;
  std::string_view calls;  // calls_json of the expected parse
};

constexpr RealOutput kRealOutputs[] = {
    {"one call", "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Rome</arg_value></tool_call>", "",
     R"([["get_weather","{\"city\": \"Rome\"}"]])"},
    {"three calls after text",
     "I'll get all three pieces of information for you now.<tool_call>get_weather<arg_key>city</arg_key>"
     "<arg_value>Rome</arg_value></tool_call><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris"
     "</arg_value></tool_call><tool_call>get_time<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>",
     "I'll get all three pieces of information for you now.",
     R"([["get_weather","{\"city\": \"Rome\"}"],["get_weather","{\"city\": \"Paris\"}"],)"
     R"(["get_time","{\"city\": \"Tokyo\"}"]])"},
    {"typed arguments",
     "<tool_call>get_forecast<arg_key>city</arg_key><arg_value>Berlin</arg_value><arg_key>days</arg_key>"
     "<arg_value>3</arg_value><arg_key>fields</arg_key><arg_value>[\"temperature\", \"wind\"]</arg_value>"
     "<arg_key>include_hourly</arg_key><arg_value>true</arg_value><arg_key>units</arg_key><arg_value>celsius"
     "</arg_value></tool_call>",
     "",
     R"([["get_forecast","{\"city\": \"Berlin\", \"days\": 3, \"fields\": [\"temperature\", \"wind\"], )"
     R"(\"include_hourly\": true, \"units\": \"celsius\"}"]])"},
    {"reasoning left in the text",
     "The user wants to know the weather in Rome. I should use the get_weather tool with the city \"Rome\"."
     "</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Rome</arg_value></tool_call>",
     "The user wants to know the weather in Rome. I should use the get_weather tool with the city \"Rome\"."
     "</think>",
     R"([["get_weather","{\"city\": \"Rome\"}"]])"},
    {"JSON array is not a call",
     R"([  {    "name": "get_weather",    "parameters": {      "city": "Tokyo"    }  },  {    "name": )"
     R"("get_time",    "parameters": {      "city": "Tokyo"    }  }])",
     R"([  {    "name": "get_weather",    "parameters": {      "city": "Tokyo"    }  },  {    "name": )"
     R"("get_time",    "parameters": {      "city": "Tokyo"    }  }])",
     "[]"},
    {"no call", "2 + 2 = **4**", "2 + 2 = **4**", "[]"},
};

void real_outputs() {
  const auto tools = tools_of(kRealTools);
  for (const auto &output : kRealOutputs) {
    const std::string what = "real GLM-5.3 output: " + std::string(output.what);
    const auto parsed = detector("glm47").detect_and_parse(std::string(output.raw), tools);
    check_eq(parsed.content, std::string(output.content), what + " content");
    check_eq(calls_json(parsed.tool_calls), std::string(output.calls), what + " calls");
    for (const std::size_t size : {1, 2, 5, 13, 64}) {
      const auto streamed = stream("glm47", kRealTools, split_every(output.raw, size));
      const std::string at = what + " streamed in " + std::to_string(size) + "-byte chunks";
      check_eq(streamed.content, std::string(output.content), at + " content");
      check_eq(calls_json(streamed.calls), std::string(output.calls), at + " calls");
    }
  }
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1 && std::string_view(argv[1]) == "--probe") {
    for (std::string line; std::getline(std::cin, line);) std::cout << probe(line) << '\n';
    return 0;
  }
  glm47_one_shot();
  glm47_streaming();
  glm45_parsing();
  constraints();
  real_outputs();
  if (failures != 0) {
    std::cerr << failures << " GLM tool-call parser checks failed\n";
    return 1;
  }
  std::cout << "GLM tool-call parser smoke passed\n";
  return 0;
}
