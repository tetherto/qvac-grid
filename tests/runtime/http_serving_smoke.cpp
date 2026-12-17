#include "qvac_grid/entrypoints/http_serving.h"
#include "qvac_grid/parser/reasoning_parser.h"
#include "qvac_grid/models/qwen3_coder/qwen3_coder_detector.h"
#include "qvac_grid/entrypoints/openai/serving_chat.h"
#include "qvac_grid/model_executor/serving_model_adapter.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_serving_model_adapter.h"

#include <cstdlib>

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

} // namespace

int main() {
  const auto normalize_ids = [](std::string_view value, bool batch) {
    const auto rid = qvac_grid::json::parse(value);
    return qvac_grid::normalize_generate_request_ids(&rid,
        batch ? std::vector<std::string>{"generated-a", "generated-b"}
              : std::vector<std::string>{"generated-a"}, batch);
  };
  require(normalize_ids(R"("client-id")", false) == std::vector<std::string>{"client-id"},
          "single /generate must preserve the supplied rid");
  require(normalize_ids(R"("client-id")", true) ==
              std::vector<std::string>{"client-id_0", "client-id_1"},
          "batch scalar rid must receive upstream's index suffixes");
  require(normalize_ids(R"(["a","b"])", true) == std::vector<std::string>{"a", "b"},
          "batch rid list must preserve per-request IDs");
  require(normalize_ids("null", false) == std::vector<std::string>{"generated-a"},
          "null rid must keep the generated ID");
  for (const auto value : {R"(["a","a"])", R"(["a"])", R"(["a",3])", "3"}) {
    bool rejected_id = false;
    try { (void)normalize_ids(value, true); }
    catch (const std::invalid_argument&) { rejected_id = true; }
    require(rejected_id, "invalid or duplicate batch request IDs must be rejected");
  }
  std::string request_id = "quoted\"-slash\\-utf8-\xc3\xa8";
  for (char byte = 0; byte < 32; ++byte) request_id.push_back(byte);
  require(qvac_grid::json::parse(qvac_grid::json::quote_string(request_id)).string() == request_id,
          "trace request IDs must round-trip every JSON control character");
  const std::vector<qvac_grid::ChatMessage> messages = {{"user", "Hi", ""}};

  bool rejected = false;

  qvac_grid::FunctionTool weather{
      "get_weather",
      R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"}}}}})",
      {{"city", "string"}, {"days", "integer"}, {"metric", "boolean"}}};
  weather.function_schema_json =
      R"({"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"}}}})";
  const auto parsed = qvac_grid::parse_qwen_tool_calls(
      "optional preamble\n<tool_call>\n<function=get_weather>\n"
      "<parameter=city>\nRome\n</parameter>\n"
      "<parameter=days>\n2\n</parameter>\n"
      "<parameter=metric>\ntrue\n</parameter>\n"
      "</function>\n</tool_call>",
      {weather});
  require(parsed.content == "optional preamble\n",
          "normal text before a tool call was not preserved");
  require(parsed.tool_calls.size() == 1 &&
              parsed.tool_calls.front().name == "get_weather" &&
              parsed.tool_calls.front().arguments_json ==
                  R"({"city": "Rome", "days": 2, "metric": true})",
          "Qwen3 Coder tool-call parsing differs from upstream");

  const auto malformed = qvac_grid::parse_qwen_tool_calls(
      "<tool_call><function=get_weather><parameter=city>Rome", {weather});
  require(malformed.tool_calls.size() == 1 && malformed.content.empty() &&
              malformed.tool_calls.front().arguments_json ==
                  R"({"city": "Rome"})",
          "truncated-call fallback differs from upstream Qwen3CoderDetector");

  qvac_grid::QwenToolCallStreamParser stream_parser({weather});
  const auto stream_first = stream_parser.parse("preamble<tool_ca");
  require(stream_first.content == "preamble" && stream_first.tool_calls.empty(),
          "streaming parser did not retain a partial tool marker");
  const auto stream_second =
      stream_parser.parse("ll>\n<function=get_weather>\n<parameter=city>\nRo");
  require(stream_second.tool_calls.size() == 1 &&
              stream_second.tool_calls.front().name == "get_weather",
          "streaming parser did not emit the function-name delta");
  const auto stream_third = stream_parser.parse(
      "me\n</parameter>\n<parameter=days>\n2\n</parameter>\n"
      "</function>\n</tool_call>");
  std::string streamed_arguments;
  for (const auto &delta : stream_third.tool_calls)
    streamed_arguments += delta.arguments;
  require(streamed_arguments == R"({"city": "Rome", "days": 2})" &&
              stream_parser.has_tool_calls(),
          "streaming argument deltas differ from upstream Qwen3CoderDetector");

  // Golden cases for the base reasoning-format detector and the Qwen3
  // detector. These include the implicit close used when a Qwen tool call
  // starts without </think> and split-marker holdback.
  auto nonstream_reasoning = *qvac_grid::make_reasoning_detector("qwen3", true, false);
  const auto separated = nonstream_reasoning.detect_and_parse(
      "work through it</think>The answer is 42.");
  require(separated.reasoning_text == "work through it" &&
              separated.normal_text == "The answer is 42.",
          "Qwen non-stream reasoning split differs from upstream");

  const auto interrupted = nonstream_reasoning.detect_and_parse(
      "need weather<tool_call><function=get_weather></function></tool_call>");
  require(interrupted.reasoning_text == "need weather" &&
              interrupted.normal_text.starts_with("<tool_call>"),
          "Qwen tool-call reasoning interruption differs from upstream");

  auto streaming_reasoning = *qvac_grid::make_reasoning_detector("qwen3", true);
  const auto reasoning_a = streaming_reasoning.parse_streaming_increment(
      "step one</thi");
  require(reasoning_a.reasoning_text == "step one" &&
              reasoning_a.normal_text.empty(),
          "reasoning parser leaked a partial end marker");
  const auto reasoning_b = streaming_reasoning.parse_streaming_increment(
      "nk>final");
  require(reasoning_b.reasoning_text.empty() &&
              reasoning_b.normal_text == "final",
          "reasoning parser failed to complete a split end marker");

  // Only the configured detector's markers are stripped from free-text
  // grammar exclusions, regardless of the tool format.
  std::vector<qvac_grid::FunctionTool> grammar_tools{weather};
  qvac_grid::ToolCallConstraint grammar_constraint;
  grammar_constraint.tools = grammar_tools;
  const auto grammar_with_reasoning = qvac_grid::json::parse(qvac_grid::tool_call_structural_tag(
      {"qwen3", "qwen3_coder"}, grammar_constraint));
  const auto grammar_without_reasoning = qvac_grid::json::parse(qvac_grid::tool_call_structural_tag(
      {"", "qwen3_coder"}, grammar_constraint));
  require(grammar_with_reasoning.at("format").at("excludes").array().empty() &&
              grammar_without_reasoning.at("format").at("excludes").array().size() == 2,
          "configured reasoning detector must own its grammar markers");
  grammar_constraint.reasoning_tokens = {"</think>"};
  require(qvac_grid::structural_tag_excludes(grammar_constraint, {"<think>", "</think>"}) ==
              R"(["<think>"])", "unrelated grammar exclusions must be retained");

  // Parsers are registered by name and any model can use any of them.
  qvac_grid::validate_chat_parsers({"qwen3", "deepseekv4"});
  bool unknown_parser_refused = false;
  try {
    qvac_grid::validate_chat_parsers({"", "kimi_k2"});
  } catch (const std::invalid_argument &error) {
    unknown_parser_refused =
        std::string(error.what()).find("qwen3_coder") != std::string::npos;
  }
  require(unknown_parser_refused, "an unregistered tool-call parser was not refused");
  require(qvac_grid::make_reasoning_detector("qwen3-thinking", false, false)
                  ->detect_and_parse("still thinking")
                  .reasoning_text == "still thinking" &&
              qvac_grid::make_reasoning_detector("qwen3", false, false)
                  ->detect_and_parse("plain answer")
                  .normal_text == "plain answer",
          "qwen3-thinking must force reasoning as upstream's ReasoningParser does");
  // detector.think_end_token, which the scheduler encodes for the reasoning
  // grammar wrapper: every registered detector ends reasoning at </think>.
  for (const std::string &name : qvac_grid::reasoning_parser_names())
    require(qvac_grid::make_reasoning_detector(name, false, false)->think_end_token() ==
                "</think>",
            (std::string("reasoning parser ") + name + " has upstream's think_end_token")
                .c_str());

  auto adapter =
      qvac_grid::make_serving_model_adapter("Qwen4ExpForConditionalGeneration");
  // `none` for both flags.
  const qvac_grid::ChatParsers qwen_parsers{};
  const std::string output = "reasoning</think><tool_call><function=get_weather>"
      "<parameter=city>Rome</parameter></function></tool_call>";
  const auto raw = qvac_grid::parse_chat_output(output, {weather}, true, true, qwen_parsers);
  require(raw.content == output && raw.reasoning_content.empty() && raw.tool_calls.empty(),
          "Qwen4Exp without parsers changed raw content");
  // Each explicit flag acts independently.
  for (bool reasoning : {false, true}) {
    for (bool tools : {false, true}) {
      const qvac_grid::ChatParsers explicit_parsers{
          reasoning ? "qwen3" : "", tools ? "qwen3_coder" : ""};
      qvac_grid::validate_chat_parsers(explicit_parsers);
      adapter->validate_parsers(explicit_parsers.reasoning_parser, explicit_parsers.tool_call_parser);
      const auto parsed_output = qvac_grid::parse_chat_output(
          output, {weather}, true, true, explicit_parsers);
      require(parsed_output.reasoning_content == (reasoning ? "reasoning" : ""),
              "explicit reasoning parser was not applied independently");
      require(parsed_output.tool_calls.size() == (tools ? 1U : 0U),
              "explicit tool parser was not applied independently");
      if (tools)
        require(parsed_output.tool_calls.front().name == "get_weather" &&
                    parsed_output.tool_calls.front().arguments_json == R"({"city": "Rome"})",
                "explicit tool parser changed the call");
      const std::string expected_content =
          (reasoning ? "" : "reasoning</think>") +
          (tools ? std::string{} : output.substr(output.find("<tool_call>")));
      require(parsed_output.content == expected_content,
              "explicit parsers changed content outside their own markup");
    }
  }

  auto deepseek =
      qvac_grid::make_serving_model_adapter("DeepseekV4ForCausalLMDSpark");
  // DeepSeek V4's parsers (what detection gives its architecture); the text
  // detectors below are the ones those names register.
  require(deepseek->architecture() == "DeepseekV4ForCausalLMDSpark",
          "DeepSeek V4 serving adapter registration");
  const qvac_grid::ChatParsers deepseek_parsers{"deepseek-v4", "deepseekv4"};
  bool mixed_parsers_refused = false;
  try {
    deepseek->validate_parsers("deepseek-v4", "qwen3_coder");
  } catch (const std::invalid_argument &) {
    mixed_parsers_refused = true;
  }
  require(mixed_parsers_refused, "DeepSeek V4 accepted mixed output parsers");
  // DeepSeek V4 prompts are encoded from the chat request through the
  // DeepSeek recipe (qvac_grid_deepseek_chat_recipe_parity checks them against
  // its golden file); there is no message-list template to render.
  bool deepseek_render_refused = false;
  try {
    (void)deepseek->render_chat(messages, {});
  } catch (const std::logic_error &) {
    deepseek_render_refused = true;
  }
  require(deepseek_render_refused,
          "DeepSeek V4 rendered a prompt outside its chat encoding adapter");
  const auto deepseek_parsed = qvac_grid::parse_chat_output(
      "analysis</think>answer\n\n<｜DSML｜tool_calls>\n"
      "<｜DSML｜invoke name=\"get_weather\">\n"
      "<｜DSML｜parameter name=\"city\" string=\"true\">Rome"
      "</｜DSML｜parameter>\n"
      "<｜DSML｜parameter name=\"days\" string=\"false\">2"
      "</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
      "</｜DSML｜tool_calls>",
      {weather}, true, true, deepseek_parsers);
  require(deepseek_parsed.reasoning_content == "analysis" &&
              deepseek_parsed.content == "answer" &&
              deepseek_parsed.tool_calls.size() == 1 &&
              deepseek_parsed.tool_calls.front().name == "get_weather" &&
              deepseek_parsed.tool_calls.front().arguments_json ==
                  R"({"city": "Rome", "days": 2})",
          "DeepSeek V4 DSML parsing differs from upstream detector");
  // DeepSeek V4.1 inherits V3.2 parsing with space-prefixed DSML names.
  // Exercise the registered text detector as well as recipe's token path.
  const qvac_grid::ChatParsers v41_parsers{"deepseek-v41", "deepseekv41"};
  qvac_grid::validate_chat_parsers(v41_parsers);
  const std::string v41_call =
      "analysis</think>answer\n\n<｜DSML｜ calls>\n"
      "<｜DSML｜ invoke name=\"get_weather\">\n"
      "<｜DSML｜ parameter name=\"city\" string=\"true\"> Rome "
      "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
  const auto v41_parsed = qvac_grid::parse_chat_output(
      v41_call, {weather}, true, true, v41_parsers);
  require(v41_parsed.reasoning_content == "analysis" && v41_parsed.content == "answer" &&
              v41_parsed.tool_calls.size() == 1 &&
              v41_parsed.tool_calls[0].name == "get_weather" &&
              v41_parsed.tool_calls[0].arguments_json == R"({"city": "Rome"})",
          "DeepSeek V4.1 registered detector differs from pinned upstream");
  for (const std::size_t width : {1u, 2u, 3u, 7u, 64u, 4096u}) {
    auto stream = qvac_grid::make_chat_stream_parser({weather}, true, true, v41_parsers);
    std::string reasoning, content, arguments, name;
    const auto collect = [&](const auto& delta) {
      reasoning += delta.reasoning_content;
      content += delta.content;
      for (const auto& call : delta.tool_calls) {
        require(call.index == 0, "V4.1 stream changed the tool index");
        if (call.name) name += *call.name;
        arguments += call.arguments;
      }
    };
    for (std::size_t at = 0; at < v41_call.size(); at += width)
      collect(stream->parse(std::string_view(v41_call).substr(at, width)));
    collect(stream->finish());
    require(reasoning == "analysis" && content == "answer" && name == "get_weather" &&
                arguments == R"({"city": "Rome"})" && stream->has_tool_calls(),
            ("V4.1 stream width=" + std::to_string(width) + " reasoning=" + reasoning +
             " content=" + content + " name=" + name + " arguments=" + arguments).c_str());
  }

  // Complete, incomplete, malformed, bare-invoke and byte-partitioned DSML
  // cases are covered by the recipe golden test.

  // Reasoning-first parse order. Every expectation below was produced by
  // running SGLang's ReasoningParser("deepseek-v4") followed by
  // FunctionCallParser(tools, "deepseekv4") on the same inputs.
  const std::string dsml_call =
      "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n"
      "<｜DSML｜parameter name=\"city\" string=\"true\">Rome</｜DSML｜parameter>\n"
      "</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
  {
    // force_reasoning without </think>: DeepSeekV4Detector has no tool start
    // token, so a DSML block does not end reasoning.
    const auto parsed = qvac_grid::parse_chat_output(
        "thinking about it" + dsml_call, {weather}, true, true, deepseek_parsers);
    require(parsed.reasoning_content == "thinking about it" + dsml_call &&
                parsed.content.empty() && parsed.tool_calls.empty(),
            "DeepSeek reasoning must not end at a DSML block");
    const auto cut_off = qvac_grid::parse_chat_output(
        "just reasoning, cut off", {weather}, true, true, deepseek_parsers);
    require(cut_off.reasoning_content == "just reasoning, cut off" &&
                cut_off.content.empty() && cut_off.tool_calls.empty(),
            "DeepSeek truncated reasoning differs from upstream");
    const auto tagged = qvac_grid::parse_chat_output(
        "<think>plan</think>answer", {weather}, false, true, deepseek_parsers);
    require(tagged.reasoning_content == "plan" && tagged.content == "answer" &&
                tagged.tool_calls.empty(),
            "DeepSeek explicit <think> tags differ from upstream");
    const auto plain = qvac_grid::parse_chat_output(
        "plain answer</think> tail", {weather}, false, true, deepseek_parsers);
    require(plain.reasoning_content.empty() &&
                plain.content == "plain answer</think> tail",
            "DeepSeek non-forced text must stay content");
    qvac_grid::ReasoningParseOptions continued;
    continued.force_reasoning = true;
    continued.previous_content = "partial</think>done ";
    const auto resumed =
        qvac_grid::parse_chat_output("rest of answer", {}, continued, deepseek_parsers);
    require(resumed.reasoning_content.empty() &&
                resumed.content == "rest of answer",
            "DeepSeek continue_final_message previous_content differs from "
            "upstream");
    const auto doubled = qvac_grid::parse_chat_output(
        "<think><think>deep</think>out", {}, true, true, deepseek_parsers);
    require(doubled.reasoning_content == "deep" && doubled.content == "out",
            "DeepSeek repeated <think> stripping differs from upstream");
  }
  {
    auto stream = qvac_grid::make_chat_stream_parser({weather}, true, true, deepseek_parsers);
    std::string reasoning;
    bool other_output = false;
    for (const std::string piece :
         {std::string("reasoning then "), std::string("<｜DS"),
          std::string("ML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n"
                      "<｜DSML｜parameter name=\"city\" string=\"true\">Ro"),
          std::string("me</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>")}) {
      const auto delta = stream->parse(piece);
      reasoning += delta.reasoning_content;
      other_output = other_output || !delta.content.empty() || !delta.tool_calls.empty();
    }
    const auto s_end = stream->finish();
    reasoning += s_end.reasoning_content;
    require(reasoning == "reasoning then " + dsml_call && !other_output &&
                s_end.content.empty() && s_end.tool_calls.empty() &&
                !stream->has_tool_calls(),
            "DeepSeek streamed reasoning must not end at a DSML block");
  }
  {
    auto stream = qvac_grid::make_chat_stream_parser({}, true, true, deepseek_parsers);
    const auto s1 = stream->parse("<think>");
    const auto s2 = stream->parse("a</thi");
    const auto s3 = stream->parse("nk>b");
    const auto s_end = stream->finish();
    require(s1.reasoning_content.empty() && s1.content.empty() &&
                s2.reasoning_content == "a" && s2.content.empty() &&
                s3.reasoning_content.empty() && s3.content == "b" &&
                s_end.reasoning_content.empty() && s_end.content.empty(),
            "DeepSeek streamed leading <think> differs from upstream");
  }
  {
    auto stream = qvac_grid::make_chat_stream_parser({}, false, true, deepseek_parsers);
    const auto s1 = stream->parse("hello ");
    const auto s2 = stream->parse("<think>x</think>y");
    const auto s_end = stream->finish();
    require(s1.reasoning_content.empty() && s1.content == "hello " &&
                s2.reasoning_content == "x" && s2.content == "y" &&
                s_end.reasoning_content.empty() && s_end.content.empty(),
            "DeepSeek mid-stream <think> differs from upstream");
  }
  {
    auto stream = qvac_grid::make_chat_stream_parser({}, true, true, deepseek_parsers);
    const auto s1 = stream->parse("cut off <");
    const auto s2 = stream->parse("/thi");
    const auto s_end = stream->finish();
    require(s1.reasoning_content == "cut off " && s1.content.empty() &&
                s2.reasoning_content.empty() && s2.content.empty() &&
                s_end.reasoning_content == "</thi" && s_end.content.empty(),
            "DeepSeek end-of-stream reasoning flush differs from upstream");
  }
  {
    auto stream = qvac_grid::make_chat_stream_parser({weather}, false, true, deepseek_parsers);
    const auto s1 = stream->parse(dsml_call);
    const auto s_end = stream->finish();
    require(s1.reasoning_content.empty() && s1.content.empty() &&
                s1.tool_calls.size() == 1 &&
                s1.tool_calls[0].name == "get_weather" &&
                s1.tool_calls[0].arguments == R"({"city": "Rome"})" &&
                s_end.tool_calls.empty() && s_end.content.empty(),
            "DeepSeek non-forced streamed tool call differs from upstream");
  }

  // DeepSeek thinking toggles. V4 reads chat_template_kwargs.thinking and
  // stays in chat mode otherwise; V4.1 follows its chat template: thinking by
  // default, enable_thinking as an alias, a null toggle as not given.
  {
    struct Case {
      const char *request;
      bool v41;
      bool thinking;
      bool thinking_mode;
    };
    const auto check = [](const Case &item, const char *message) {
      const auto root = qvac_grid::json::parse(item.request);
      const auto knobs = qvac_grid::detail::deepseek_v4_chat::resolve_deepseek_chat_knobs(
          root.object(), item.v41);
      if (knobs.thinking != item.thinking || knobs.thinking_mode != item.thinking_mode)
        throw std::runtime_error(std::string(message) + ": " + item.request);
    };
    ::unsetenv("SGLANG_DEFAULT_THINKING");
    for (const Case &item : {
             Case{R"({})", false, false, false},
             Case{R"({"chat_template_kwargs":{"enable_thinking":true}})", false, false, false},
             Case{R"({"chat_template_kwargs":{"thinking":true}})", false, true, true},
             Case{R"({})", true, true, true},
             Case{R"({"chat_template_kwargs":{}})", true, true, true},
             Case{R"({"chat_template_kwargs":{"thinking":true}})", true, true, true},
             Case{R"({"chat_template_kwargs":{"thinking":false}})", true, false, false},
             Case{R"({"chat_template_kwargs":{"enable_thinking":true}})", true, true, true},
             Case{R"({"chat_template_kwargs":{"enable_thinking":false}})", true, false, false},
             Case{R"({"chat_template_kwargs":{"thinking":false,"enable_thinking":true}})", true,
                  false, false},
             Case{R"({"chat_template_kwargs":{"thinking":null,"enable_thinking":false}})", true,
                  false, false},
             Case{R"({"chat_template_kwargs":{"thinking":null}})", true, true, true},
             Case{R"({"reasoning_effort":"none"})", true, false, false},
             Case{R"({"reasoning_effort":"high"})", true, true, true},
             Case{R"({"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":true}})",
                  true, true, true},
             Case{R"({"chat_template_kwargs":{"reasoning_effort":"none"}})", true, false, false},
             Case{R"({"reasoning_effort":"none","chat_template_kwargs":{"reasoning_effort":"max"}})",
                  true, true, true},
             Case{R"({"reasoning":{"enabled":false}})", true, false, false},
             Case{R"({"reasoning":{"enabled":true}})", true, true, true},
         })
      check(item, "DeepSeek thinking toggles");
    // The server-wide default decides only when the request is silent.
    ::setenv("SGLANG_DEFAULT_THINKING", "false", 1);
    for (const Case &item : {
             Case{R"({})", true, false, false},
             Case{R"({"chat_template_kwargs":{"enable_thinking":true}})", true, true, true},
             Case{R"({"reasoning_effort":"high"})", true, true, true},
         })
      check(item, "DeepSeek thinking toggles with the default off");
    ::setenv("SGLANG_DEFAULT_THINKING", "true", 1);
    check(Case{R"({"chat_template_kwargs":{"enable_thinking":false}})", true, false, false},
          "DeepSeek thinking toggles with the default on");
    check(Case{R"({})", false, true, false}, "DeepSeek V4 default thinking variable");
    ::unsetenv("SGLANG_DEFAULT_THINKING");
  }

  bool unsupported_adapter_rejected = false;
  try {
    (void)qvac_grid::make_serving_model_adapter("UnknownForCausalLM");
  } catch (const std::runtime_error &) {
    unsupported_adapter_rejected = true;
  }
  require(unsupported_adapter_rejected,
          "unknown architecture silently selected a serving format");

  std::cout << "HTTP serving manager smoke test passed\n";
  return 0;
}
