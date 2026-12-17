// CPU-only checks of the /v1/responses frontend: the responses_adapters
// translations against values produced by SGLang, the request conversion
// and validation, and the error envelope. No checkpoint, tokenizer or GPU.
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main
#include "../../src/entrypoints/openai/responses_adapters.h"

using namespace qvac_grid::http;
using Ordered = qvac_grid::http::responses::Ordered;

namespace {

int failures = 0;
void check(bool ok, std::string_view what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}
template <class A, class B>
void expect_eq(const A &actual, const B &expected, std::string_view what) {
  if (!(actual == expected)) {
    std::cerr << "FAIL: " << what << "\n  actual:   " << actual << "\n  expected: " << expected
              << '\n';
    ++failures;
  }
}

// A chat template stand-in: renders the request JSON, so a mid-conversation
// system message "renders in place" only when inline_system is set.
class Adapter final : public qvac_grid::ServingModelAdapter {
 public:
  explicit Adapter(bool inline_system) : inline_system_(inline_system) {}
  std::string_view architecture() const noexcept override { return "fixture"; }
  std::string render_chat(const std::vector<qvac_grid::ChatMessage> &,
                          const qvac_grid::ChatTemplateOptions &options) const override {
    return inline_system_ ? options.request_json : std::string("no inline system");
  }

 private:
  bool inline_system_;
};

Ordered convert(std::string_view body, const Adapter &adapter,
                std::shared_ptr<ResponsesRequestState> &state,
                const qvac_grid::ChatParsers &parsers = {"", "qwen3_coder"}) {
  return Ordered::parse(convert_responses_request(body, adapter, parsers, "served", state));
}

// The rejection a request draws: status, type, param and message.
std::string rejection(std::string_view body, const Adapter &adapter) {
  std::shared_ptr<ResponsesRequestState> state;
  try {
    (void)convert_responses_request(body, adapter, {"", "qwen3_coder"}, "served", state);
  } catch (const ResponsesHttpError &error) {
    return std::to_string(error.status()) + " " + error.type() + " " +
           error.param().value_or("null") + " " + error.what();
  }
  return "accepted";
}

void adapters() {
  namespace r = qvac_grid::http::responses;
  // encode_custom_tool_input: json.dumps({"input": payload}, ensure_ascii=False).
  expect_eq(r::encode_custom_tool_input("a\"b\nc\t\xf0\x9f\x99\x82 \xc3\xbc"),
        std::string("{\"input\": \"a\\\"b\\nc\\t\xf0\x9f\x99\x82 \xc3\xbc\"}"), "encode custom");
  expect_eq(r::encode_custom_tool_input(""), std::string("{\"input\": \"\"}"), "encode empty");
  // decode_custom_tool_input.
  expect_eq(r::decode_custom_tool_input("{\"input\": \"hi\\nthere\"}"), std::string("hi\nthere"),
        "decode custom");
  expect_eq(r::decode_custom_tool_input("{\"input\":\"x\",\"extra\":1}"), std::string("x"),
        "decode with extra key");
  expect_eq(r::decode_custom_tool_input("not json"), std::string("not json"), "decode raw");
  expect_eq(r::decode_custom_tool_input("{\"other\":\"v\"}"), std::string("v"), "decode single key");
  expect_eq(r::decode_custom_tool_input("[\"input\"]"), std::string("[\"input\"]"), "decode array");
  expect_eq(r::decode_custom_tool_input("{\"input\": 5}"), std::string("{\"input\": 5}"),
        "decode non-string");
  // decode_custom_tool_input_prefix.
  const std::pair<std::string_view, std::string_view> prefixes[] = {
      {"{\"input\": \"ab", "ab"},
      {"{\"input\": \"a\\", "a"},
      {"{\"input\": \"a\\u00", "a"},
      {"{\"input\": \"a\\ud83d\\ude42b", "a\xf0\x9f\x99\x82" "b"},
      {"{\"inp", ""},
      {"{\"input\": \"done\"}", "done"},
      {"{ \"input\" : \"sp", "sp"}};
  for (const auto &[buffer, expected] : prefixes)
    expect_eq(r::decode_custom_tool_input_prefix(buffer), std::string(expected),
          "prefix " + std::string(buffer));
  // custom_tool_description and the shim schema.
  expect_eq(r::custom_tool_description("Apply a patch",
                                   Ordered::parse(R"({"type":"grammar","syntax":"lark","definition":"start: x"})"))
            .value_or("None"),
        std::string("Apply a patch\n\nThe payload must conform to this lark grammar:\nstart: x"),
        "custom description");
  check(!r::custom_tool_description(nullptr, Ordered::parse(R"({"type":"text"})")),
        "text format has no description");
  expect_eq(r::python_json_dumps(r::custom_tool_parameters()),
        std::string(R"({"type": "object", "properties": {"input": {"type": "string", "description": "The freeform text payload for this tool."}}, "required": ["input"], "additionalProperties": false})"),
        "custom parameters");
  // label_developer_content.
  expect_eq(r::label_developer_content("be terse").get<std::string>(),
        std::string("Developer instructions:\nbe terse"), "developer label");
  expect_eq(r::python_json_dumps(r::label_developer_content(Ordered::parse(
            R"([{"type":"input_text","text":"x"},{"type":"input_text","text":"y"}])"))),
        std::string(R"([{"type": "input_text", "text": "Developer instructions:\nx"}, {"type": "input_text", "text": "y"}])"),
        "developer label parts");
  // The reasoning-state blob: zlib.compress output decodes, and the
  // stored-block encoding round-trips.
  const std::string trace = "Let me think\xe2\x80\xa6 about \"quotes\" and \xc3\xbcn\xc3\xaf" "code "
                            "\xf0\x9f\x99\x82\nline2";
  expect_eq(r::decode_reasoning_state(
            "sglang-reasoning-v1.eJzzSS1RyE1VKMnIzMt-1LBMITEpv7REQamwNL8ktVhJITEvReHwnrzD65PzU1IVPsyf2cSVk5mXagQAaikWuQ==")
            .value_or("<none>"),
        trace, "decode upstream blob");
  expect_eq(r::decode_reasoning_state(r::encode_reasoning_state(trace)).value_or("<none>"), trace,
        "blob round trip");
  const std::string large(200000, 'x');
  expect_eq(r::decode_reasoning_state(r::encode_reasoning_state(large)).value_or("").size(),
        large.size(), "multi-block blob round trip");
  check(!r::decode_reasoning_state("other-prefix.eJwDAAAAAAE="), "foreign blob");
  check(!r::decode_reasoning_state("sglang-reasoning-v1.!!!"), "bad base64");
  check(!r::decode_reasoning_state(Ordered(5)), "non-string blob");
}

void conversion() {
  const Adapter merged(false), in_place(true);
  std::shared_ptr<ResponsesRequestState> state;
  // A Codex-shaped turn: instructions, developer and user messages, a
  // replayed reasoning item (encrypted state), a function call and its
  // output, a custom tool, and reasoning.summary.
  const std::string blob = qvac_grid::http::responses::encode_reasoning_state("thought");
  const std::string codex = R"({"model":"served","instructions":"sys","stream":true,
    "input":[
      {"type":"message","role":"developer","content":[{"type":"input_text","text":"dev"}]},
      {"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]},
      {"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":")" + blob + R"("},
      {"type":"message","role":"assistant","id":"msg_1","content":[{"type":"output_text","text":"calling"}],"phase":"commentary"},
      {"type":"function_call","call_id":"call_1","name":"exec","arguments":"{\"cmd\":\"ls\"}"},
      {"type":"function_call_output","call_id":"call_1","output":"a.txt"},
      {"type":"custom_tool_call","call_id":"call_2","name":"apply_patch","input":"*** Begin"},
      {"type":"custom_tool_call_output","call_id":"call_2","output":[{"type":"input_text","text":"ok"}]}],
    "tools":[{"type":"function","name":"exec","description":"run","parameters":{"type":"object"},"strict":false},
             {"type":"custom","name":"apply_patch","description":"patch","format":{"type":"grammar","syntax":"lark","definition":"start: x"}},
             {"type":"web_search"}],
    "tool_choice":"auto","parallel_tool_calls":true,"reasoning":{"summary":"auto"},
    "store":false,"include":["reasoning.encrypted_content"],"prompt_cache_key":"k"})";
  const Ordered chat = convert(codex, merged, state);
  const auto &messages = chat.at("messages");
  expect_eq(messages.size(), std::size_t{6}, "codex message count");
  expect_eq(messages[0].dump(), Ordered::parse(R"({"role":"system","content":"sys\n\nDeveloper instructions:\ndev"})").dump(),
        "system messages coalesce");
  expect_eq(messages[2].at("reasoning_content").get<std::string>(), std::string("thought"),
        "encrypted reasoning replays");
  expect_eq(messages[2].at("content").dump(), std::string(R"([{"type":"text","text":"calling"}])"),
        "assistant turn merges its message");
  expect_eq(messages[2].at("tool_calls")[0].at("function").at("arguments").get<std::string>(),
        std::string("{\"cmd\":\"ls\"}"), "function call arguments");
  expect_eq(messages[3].dump(), std::string(R"({"role":"tool","tool_call_id":"call_1","content":"a.txt"})"),
        "function call output");
  expect_eq(messages[4].at("tool_calls")[0].at("function").at("arguments").get<std::string>(),
        std::string("{\"input\": \"*** Begin\"}"), "custom call shim");
  expect_eq(messages[5].at("content").get<std::string>(), std::string("ok"), "flattened output");
  expect_eq(chat.at("tools").size(), std::size_t{2}, "built-in tools are not chat tools");
  expect_eq(chat.at("tools")[1].at("function").at("parameters").at("required")[0].get<std::string>(),
        std::string("input"), "custom tool shim schema");
  expect_eq(chat.at("tool_choice").get<std::string>(), std::string("auto"), "tool choice");
  check(state->wants_summary && state->include_encrypted_reasoning && state->can_call_tools,
        "codex output flags");
  expect_eq(state->custom_tool_names.size(), std::size_t{1}, "custom tool names");
  expect_eq(state->reasoning_json, std::string(R"({"effort":"medium","summary":null})"),
        "reasoning echo defaults effort to medium");
  expect_eq(state->store_json, std::string("false"), "store echo");
  // With inline system support the developer message keeps its place.
  const Ordered inline_chat = convert(codex, in_place, state);
  expect_eq(inline_chat.at("messages").size(), std::size_t{7}, "inline system keeps the developer turn");
  // reasoning.effort none disables thinking; existing kwargs win.
  const Ordered none = convert(
      R"({"model":"served","input":"x","reasoning":{"effort":"none"},"chat_template_kwargs":{"thinking":true}})", merged,
      state);
  expect_eq(none.at("chat_template_kwargs").dump(), std::string(R"({"thinking":true,"enable_thinking":false})"),
        "effort none");
  expect_eq(state->reasoning_json, std::string(R"({"effort":null,"summary":null})"), "none is not echoed");
  // max_output_tokens is applied after the chat parse (finish_responses_request).
  const Ordered budget = convert(R"({"model":"served","input":"x","max_output_tokens":10})", merged, state);
  check(!budget.contains("max_tokens") && state->max_output_tokens == 10, "output budget");
  // Named custom tool choice nests the chat way.
  const Ordered named = convert(
      R"({"model":"served","input":"x","tools":[{"type":"custom","name":"p"}],"tool_choice":{"type":"custom","name":"p"}})",
      merged, state);
  expect_eq(named.at("tool_choice").dump(), std::string(R"({"type":"function","function":{"name":"p"}})"),
        "named custom choice");
  expect_eq(state->tool_choice_json, std::string(R"({"type":"custom","name":"p"})"), "named choice echo");
  check(!state->parse_required_json, "a tool parser owns required output");
  (void)convert(R"({"model":"served","input":"x","tools":[{"type":"function","name":"f"}],"tool_choice":"required"})",
                merged, state, {"", ""});
  check(state->parse_required_json, "required without a parser is the JSON array");
  // text.format json_schema becomes the chat response_format.
  const Ordered schema = convert(
      R"({"model":"served","input":"x","text":{"format":{"type":"json_schema","name":"n","schema":{"type":"object"},"strict":true}}})",
      merged, state);
  expect_eq(schema.at("response_format").dump(),
        std::string(R"({"type":"json_schema","json_schema":{"name":"n","schema":{"type":"object"}}})"),
        "json schema format");
  expect_eq(state->text_json, std::string(R"({"format":{"name":"n","schema":{"type":"object"},"type":"json_schema","strict":true}})"),
        "text echo");
}

void rejections() {
  const Adapter adapter(false);
  const std::string store =
      "Response store is disabled. Stateful Responses require --enable-response-store on a "
      "standalone server; response storage is unavailable in PD mode.";
  expect_eq(rejection(R"({"input":"x","previous_response_id":"resp_1"})", adapter),
        "400 invalid_request_error previous_response_id " + store, "previous_response_id");
  expect_eq(rejection(R"({"input":"x","background":true})", adapter),
        "400 invalid_request_error background " + store, "background");
  expect_eq(rejection(R"({"input":"x","model":"other"})", adapter),
        std::string("404 invalid_request_error model The model 'other' does not exist"), "model");
  expect_eq(rejection(R"({"input":"x","tools":[{"type":"shell"}]})", adapter),
        std::string("400 invalid_request_error tools Shell tools are not supported by this model"),
        "shell tool");
  expect_eq(rejection(R"({"input":"x","tools":[{"type":"web_search"}],"tool_choice":"required"})", adapter),
        std::string("400 invalid_request_error null tool_choice=\"required\" requires at least one "
                    "tool with type=\"function\" or type=\"custom\"; other built-in tool types "
                    "cannot be forced."),
        "required without a callable tool");
  expect_eq(rejection(R"({"input":"x","tools":[{"type":"function","name":"f"}],"tool_choice":{"type":"function","name":"g"}})",
                  adapter),
        std::string("400 invalid_request_error tool_choice Tool 'g' is not declared in tools"),
        "undeclared named tool");
  expect_eq(rejection(R"({"input":"x","stream":true,"include":["message.output_text.logprobs"]})", adapter),
        std::string("400 invalid_request_error logprobs logprobs are not supported in streaming mode"),
        "stream logprobs");
  expect_eq(rejection(R"({"input":[{"type":"item_reference","id":"x"}]})", adapter),
        std::string("400 invalid_request_error null Unsupported Responses API input item type: "
                    "'item_reference' None"),
        "unsupported input item");
  expect_eq(rejection(R"({"model":"served","input":"x","max_output_tokens":1})", adapter),
        std::string("400 invalid_request_error null max_new_tokens must be at least 0, got -1."),
        "negative output budget");
  expect_eq(rejection(R"({"input":"x"})", adapter),
        std::string("400 invalid_request_error null 1 validation error for ChatCompletionRequest\n"
                    "model\n  Input should be a valid string [type=string_type, input_value=None, "
                    "input_type=NoneType]\n    For further information visit "
                    "https://errors.pydantic.dev/2.14/v/string_type None"),
        "omitted model fails the chat request as upstream");
  check(rejection(R"({"tools":[]})", adapter).starts_with("400 Bad Request null input"),
        "missing input is a validation error");
  expect_eq(responses_error_json(404, "m", "invalid_request_error", "model"),
        std::string(R"({"error":{"message":"m","type":"invalid_request_error","param":"model","code":404}})"),
        "error envelope");
}

}  // namespace

int main() {
  adapters();
  conversion();
  rejections();
  if (failures) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "http_responses_smoke: ok\n";
  return 0;
}
