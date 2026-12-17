// DeepSeek V4 and V4.1 chat-API parity with SGLang and deepseek-recipe 0.2.0,
// no GPU: every case of a golden file
// (tests/deepseek/data/deepseek_v4_chat_golden.json or
// deepseek_v41_chat_golden.json, written by
// tests/integration/deepseek_chat_recipe_golden.py from the reference chat
// serving) runs through the production HTTP request parser and the chat
// output path, and must match byte for byte:
//
// - render: prompt token ids, rendered prompt text, require_reasoning,
//   skip_special_tokens, or the 400 message, for the served flags (no
//   parsers) and with --reasoning-parser deepseek-v4 --tool-call-parser
//   deepseekv4;
// - parse: the non-streamed choice (content, reasoning_content, tool calls,
//   finish_reason, matched_stop) and the per-token stream deltas.
//
// Usage: qvac_grid_deepseek_chat_recipe_parity MODEL_DIRECTORY GOLDEN_JSON
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main
using namespace qvac_grid::http;

#include "qvac_grid/models/deepseek_v4/deepseek_recipe.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

namespace {

using qvac_grid::deepseek_recipe::Json;

std::string read_text(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot read " + path.string());
  return std::string(std::istreambuf_iterator<char>(input), {});
}

std::string ids_digest(const std::vector<std::uint32_t> &ids) {
  std::string joined;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i) joined.push_back(',');
    joined += std::to_string(ids[i]);
  }
  return qvac_grid::sha256_hex(joined);
}

std::vector<std::uint32_t> json_ids(const Json &value) {
  std::vector<std::uint32_t> ids;
  for (const Json &id : value.as_array()) ids.push_back(static_cast<std::uint32_t>(id.as_uint()));
  return ids;
}

std::string show(const std::string &text) { return qvac_grid::json::quote_string(text).substr(0, 600); }

// Golden requests this server refuses on purpose, by refusal message prefix,
// and whether the refusal is recorded for V4.1 too.
struct RecordedRefusal {
  std::string_view prefix;
  bool v41;
};
constexpr RecordedRefusal kRecordedRefusals[] = {
    // tool_choice required/named without --tool-call-parser: the JSON-schema
    // tool-call constraint is not supported (V4 only).
    {"tool_choice 'required' or a named function without --tool-call-parser is not supported", false},
    // HTTP(S) image URLs on a multimodal checkpoint (V4.1): this server fetches
    // no media over the network (docs/RUNNING.md); the reference server accepts
    // the part and fetches the URL later.
    {"image URLs are not supported; send the image inline as base64 data", true},
};

struct Failures {
  std::size_t passed = 0;
  std::vector<std::string> deviations;
  std::vector<std::string> messages;
  void fail(const std::string &name, const std::string &what) {
    messages.push_back(name + ": " + what);
  }
};

void apply_env(const Json &env) {
  for (const char *name : {"SGLANG_DEFAULT_THINKING", "SGLANG_DSV4_REASONING_EFFORT", "SGLANG_DSV41_REASONING_EFFORT", "SGLANG_TOOL_STRICT_LEVEL"})
    ::unsetenv(name);
  // The golden files were recorded with thinking off by default; V4.1 thinks
  // by default unless the variable says otherwise.
  ::setenv("SGLANG_DEFAULT_THINKING", "0", 1);
  for (const auto &[name, value] : env.as_object())
    ::setenv(name.c_str(), value.as_string().c_str(), 1);
}

qvac_grid::ChatParsers server_parsers(const Json &servers, const std::string &server) {
  qvac_grid::ChatParsers parsers;
  const Json &args = *servers.find(server);
  if (const Json *reasoning = args.find("reasoning_parser")) parsers.reasoning_parser = reasoning->as_string();
  if (const Json *tool = args.find("tool_call_parser")) parsers.tool_call_parser = tool->as_string();
  return parsers;
}

GenerationRequest parse_chat(const Json &payload, qvac_grid::NativeTokenizerManager &tokenizer,
                             const qvac_grid::ServingModelAdapter &adapter,
                             const qvac_grid::ChatParsers &parsers, std::int64_t vocab_size) {
  Request request;
  request.method = "POST";
  request.path = "/v1/chat/completions";
  request.body = qvac_grid::deepseek_recipe::python_dumps_compact(payload);
  RequestCapabilities capabilities;
  capabilities.parsers = parsers;
  return parse_generation_request(request, tokenizer, adapter, "parity", 131072, vocab_size,
                                  capabilities);
}

void check_render(const Json &golden, const std::filesystem::path &model,
                  qvac_grid::NativeTokenizerManager &tokenizer, std::int64_t vocab_size,
                  Failures &failures) {
  for (const Json &item : golden.find("render")->as_array()) {
    const std::string name = item.find("name")->as_string();
    apply_env(*item.find("env"));
    for (const auto &[server, expected] : item.find("servers")->as_object()) {
      const std::string label = name + "[" + server + "]";
      const auto parsers = server_parsers(*golden.find("servers"), server);
      std::optional<GenerationRequest> parsed;
      std::string error;
      try {
        // The adapter reads SGLANG_DSV4_REASONING_EFFORT when it is built.
        const auto adapter = qvac_grid::make_serving_model_adapter(golden.find("architecture") ? golden.find("architecture")->as_string() : "DeepseekV4ForCausalLM", model);
        adapter->validate_parsers(parsers.reasoning_parser, parsers.tool_call_parser);
        parsed = parse_chat(*item.find("request"), tokenizer, *adapter, parsers, vocab_size);
      } catch (const std::invalid_argument &exception) {
        error = exception.what();
      }
      if (const Json *kind = expected.find("error")) {
        if (parsed) {
          failures.fail(label, "upstream rejected (" + expected.find("message")->as_string() +
                                   ") but native rendered " + show(parsed->prompt_text));
        } else if (kind->as_string() == "request" &&
                   error != expected.find("message")->as_string()) {
          failures.fail(label, "400 message " + show(error) + " != upstream " +
                                   show(expected.find("message")->as_string()));
        } else {
          ++failures.passed;
        }
        continue;
      }
      if (!parsed) {
        const bool is_v41 = golden.find("architecture") &&
            golden.find("architecture")->as_string() == "DeepseekV41ForCausalLM";
        const bool recorded =
            std::any_of(std::begin(kRecordedRefusals), std::end(kRecordedRefusals),
                        [&](const RecordedRefusal &refusal) {
                          return (!is_v41 || refusal.v41) && error.starts_with(refusal.prefix);
                        });
        if (recorded)
          failures.deviations.push_back(label + ": " + error);
        else
          failures.fail(label, "native rejected (" + error + ") but upstream rendered");
        continue;
      }
      std::vector<std::string> problems;
      if (const Json *ids = expected.find("input_ids")) {
        const auto want = json_ids(*ids);
        if (parsed->prompt_token_ids != want) {
          std::size_t at = 0;
          while (at < want.size() && at < parsed->prompt_token_ids.size() &&
                 want[at] == parsed->prompt_token_ids[at])
            ++at;
          problems.push_back("input_ids differ at " + std::to_string(at) + " (native " +
                             std::to_string(parsed->prompt_token_ids.size()) + " ids, upstream " +
                             std::to_string(want.size()) + ")");
        }
        // No rendered text when the request's input_ids skip encoding.
        const Json &text = *expected.find("text");
        const std::string want_text = text.is_null() ? std::string() : text.as_string();
        if (parsed->prompt_text != want_text)
          problems.push_back("text " + show(parsed->prompt_text) + " != upstream " +
                             show(want_text));
      } else {
        if (parsed->prompt_token_ids.size() != expected.find("input_ids_len")->as_uint() ||
            ids_digest(parsed->prompt_token_ids) != expected.find("input_ids_sha256")->as_string())
          problems.push_back("input_ids digest differs (native " +
                             std::to_string(parsed->prompt_token_ids.size()) + " ids)");
        if (qvac_grid::sha256_hex(parsed->prompt_text) != expected.find("text_sha256")->as_string())
          problems.push_back("text digest differs");
      }
      if (const Json* constraint = expected.find("constraint")) {
        const std::string native = parsed->constraint.empty() ? "null" :
            qvac_grid::deepseek_recipe::stringify_spaced(qvac_grid::deepseek_recipe::parse_python_json(parsed->constraint));
        const std::string want = qvac_grid::deepseek_recipe::stringify_spaced(*constraint);
        if (native != want) {
          std::size_t at = 0;
          while (at < native.size() && at < want.size() && native[at] == want[at]) ++at;
          const auto start = at > 60 ? at - 60 : 0;
          problems.push_back("structural tag differs at " + std::to_string(at) + ": " +
                             show(native.substr(start, 200)) + " != upstream " + show(want.substr(start, 200)));
        }
      }
      if (parsed->sampling.require_reasoning != expected.find("require_reasoning")->as_bool())
        problems.push_back("require_reasoning differs");
      if (parsed->skip_special_tokens != expected.find("skip_special_tokens")->as_bool())
        problems.push_back("skip_special_tokens differs");
      if (problems.empty()) {
        ++failures.passed;
      } else {
        for (const auto &problem : problems) failures.fail(label, problem);
      }
    }
  }
  apply_env(Json::object());
}

FinishInfo golden_finish(const Json &finish, std::size_t output_tokens) {
  FinishInfo info;
  const std::string &type = finish.find("type")->as_string();
  if (type == "stop") {
    info.type = FinishInfo::Type::Stop;
    const Json &matched = *finish.find("matched");
    if (matched.is_string())
      info.matched_string = matched.as_string();
    else
      info.matched_token_id = static_cast<std::uint32_t>(matched.as_uint());
  } else if (type == "length") {
    info.type = FinishInfo::Type::Length;
    info.length = output_tokens;
  } else {
    info.type = FinishInfo::Type::Abort;
    info.message = "aborted";
  }
  return info;
}

Json delta_pieces(const qvac_grid::ChatOutputDelta &delta) {
  std::vector<Json> pieces;
  if (!delta.reasoning.empty())
    pieces.push_back(Json::object({{"reasoning", Json::string(delta.reasoning)}}));
  if (!delta.content.empty())
    pieces.push_back(Json::object({{"content", Json::string(delta.content)}}));
  for (const auto &call : delta.tool_calls)
    pieces.push_back(Json::object(
        {{"tool_call",
          Json::object({{"index", Json::unsigned_integer(call.index)},
                        {"name", call.name ? Json::string(*call.name) : Json::null()},
                        {"arguments", Json::string(call.arguments)}})}}));
  return Json::array(std::move(pieces));
}

void check_parse(const Json &golden, const std::filesystem::path &model,
                 qvac_grid::NativeTokenizerManager &tokenizer, std::int64_t vocab_size,
                 Failures &failures) {
  apply_env(Json::object());
  const auto parsers = server_parsers(*golden.find("servers"), "parsers");
  const auto adapter = qvac_grid::make_serving_model_adapter(golden.find("architecture") ? golden.find("architecture")->as_string() : "DeepseekV4ForCausalLM", model);
  qvac_grid::NativeDetokenizerManager detokenizer(model);
  for (const Json &item : golden.find("parse")->as_array()) {
    const std::string name = "parse:" + item.find("name")->as_string();
    const GenerationRequest request =
        parse_chat(*item.find("request"), tokenizer, *adapter, parsers, vocab_size);
    if (!request.output_parser) {
      failures.fail(name, "no token-id output parser with the DeepSeek parsers configured");
      continue;
    }
    const auto output_ids = json_ids(*item.find("output_ids"));
    const Json &expected = *item.find("result");
    std::vector<std::string> problems;
    // The non-streamed choice through the server's response builder.
    ChoiceOutput choice;
    choice.result.output_token_ids = output_ids;
    choice.finish = golden_finish(*item.find("finish_reason"), output_ids.size());
    const auto rendered = qvac_grid::json::parse(chat_choice_json(choice, request, 0, detokenizer));
    const auto &message = rendered.object().at("message").object();
    const auto expect_string = [&](const char *key, const qvac_grid::json::Value &native,
                                   const Json &want) {
      const bool equal = want.is_null() ? native.is_null()
                                        : native.is_string() && native.string() == want.as_string();
      if (!equal)
        problems.push_back(std::string(key) + " " +
                           (native.is_string() ? show(native.string()) : std::string("null")) +
                           " != upstream " + (want.is_null() ? std::string("null") : show(want.as_string())));
    };
    expect_string("content", message.at("content"), *expected.find("content"));
    expect_string("reasoning_content", message.at("reasoning_content"), *expected.find("reasoning"));
    const Json &want_calls = *expected.find("tool_calls");
    // The golden chat message omits absent tool_calls.
    static const qvac_grid::json::Value kNoCalls;
    const auto found_calls = message.find("tool_calls");
    const auto &native_calls = found_calls == message.end() ? kNoCalls : found_calls->second;
    if (want_calls.is_null() != native_calls.is_null()) {
      problems.push_back("tool_calls presence differs");
    } else if (!want_calls.is_null()) {
      if (native_calls.array().size() != want_calls.as_array().size()) {
        problems.push_back("tool call count differs");
      } else {
        for (std::size_t i = 0; i < want_calls.as_array().size(); ++i) {
          const Json &want = want_calls.as_array()[i];
          const auto &call = native_calls.array()[i].object();
          const auto &function = call.at("function").object();
          if (static_cast<std::uint64_t>(call.at("index").integer()) != want.find("index")->as_uint() ||
              function.at("name").string() != want.find("name")->as_string() ||
              function.at("arguments").string() != want.find("arguments")->as_string())
            problems.push_back("tool call " + std::to_string(i) + " differs: " +
                               show(function.at("name").string()) + " " +
                               show(function.at("arguments").string()) + " != upstream " +
                               show(want.find("arguments")->as_string()));
        }
      }
    }
    if (rendered.object().at("finish_reason").string() != expected.find("finish_type")->as_string())
      problems.push_back("finish_reason " + rendered.object().at("finish_reason").string() +
                         " != upstream " + expected.find("finish_type")->as_string());
    const auto &matched = rendered.object().at("matched_stop");
    const Json &want_matched = *expected.find("finish_matched");
    const bool matched_equal =
        want_matched.is_null()     ? matched.is_null()
        : want_matched.is_string() ? matched.is_string() && matched.string() == want_matched.as_string()
                                   : matched.is_number() &&
                                         static_cast<std::uint64_t>(matched.integer()) == want_matched.as_uint();
    if (!matched_equal) problems.push_back("matched_stop differs");

    // The stream, one engine chunk per token.
    const auto parser = request.output_parser();
    const Json &steps = *expected.find("stream");
    bool has_tool_calls = false;
    for (std::size_t step = 0; step < output_ids.size(); ++step) {
      const std::span<const std::uint32_t> new_ids(output_ids.data() + step, 1);
      const bool last = step + 1 == output_ids.size();
      const auto delta =
          last ? parser->finish(new_ids, chat_output_finish(choice.finish), request.no_stop_trim)
               : parser->feed(new_ids);
      if (!delta.tool_calls.empty()) has_tool_calls = true;
      const std::string native_step = qvac_grid::deepseek_recipe::stringify_spaced(delta_pieces(delta));
      const std::string want_step = qvac_grid::deepseek_recipe::stringify_spaced(steps.as_array()[step]);
      if (native_step != want_step) {
        problems.push_back("stream step " + std::to_string(step) + " " + show(native_step) +
                           " != upstream " + show(want_step));
        break;
      }
    }
    if (has_tool_calls != expected.find("stream_has_tool_calls")->as_bool())
      problems.push_back("stream has_tool_calls differs");
    if (problems.empty()) {
      ++failures.passed;
    } else {
      for (const auto &problem : problems) failures.fail(name, problem);
    }
  }
}

void check_text_detector(const Json& golden, Failures& failures) {
  const Json* cases = golden.find("text_detector");
  if (!cases) return;
  apply_env(Json::object());
  auto parsers = server_parsers(*golden.find("servers"), "parsers");
  parsers.reasoning_parser.clear();
  for (const auto& item : cases->as_array()) {
    std::vector<qvac_grid::FunctionTool> tools;
    if (const Json* sent = item.find("request")->find("tools"))
      for (const auto& value : sent->as_array()) {
        qvac_grid::FunctionTool tool;
        tool.name = value.find("function")->find("name")->as_string();
        tools.push_back(std::move(tool));
      }
    const auto& text = item.find("text")->as_string();
    const auto parsed = qvac_grid::parse_chat_output(text, tools, false, false, parsers);
    std::vector<Json> calls;
    for (const auto& call : parsed.tool_calls)
      calls.push_back(Json::object({{"name", Json::string(call.name)},
                                   {"arguments", Json::string(call.arguments_json)}}));
    const Json actual = Json::object({{"content", Json::string(parsed.content)}, {"calls", Json::array(calls)}});
    const auto compare = [&](const Json& actual, const Json& expected, const std::string& label) {
      if (qvac_grid::deepseek_recipe::stringify_spaced(actual) != qvac_grid::deepseek_recipe::stringify_spaced(expected))
        failures.fail("text_detector:" + item.find("name")->as_string() + label,
                      show(qvac_grid::deepseek_recipe::stringify_spaced(actual)) + " != upstream " +
                      show(qvac_grid::deepseek_recipe::stringify_spaced(expected)));
      else ++failures.passed;
    };
    compare(actual, *item.find("nonstream"), "[nonstream]");
    for (const auto& stream_case : item.find("streams")->as_array()) {
      const auto stream = qvac_grid::make_chat_stream_parser(tools, false, false, parsers);
      const auto& chunks = stream_case.find("chunks")->as_array();
      const auto& steps = stream_case.find("steps")->as_array();
      for (std::size_t at = 0; at <= chunks.size(); ++at) {
        const auto delta = at == chunks.size() ? stream->finish() : stream->parse(chunks[at].as_string());
        calls.clear();
        for (const auto& call : delta.tool_calls)
          calls.push_back(Json::object({{"index", Json::unsigned_integer(call.index)},
                                       {"name", call.name ? Json::string(*call.name) : Json::null()},
                                       {"arguments", Json::string(call.arguments)}}));
        compare(Json::object({{"content", Json::string(delta.content)}, {"calls", Json::array(calls)}}),
                steps[at], "[stream step " + std::to_string(at) + "]");
      }
    }
  }
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 3)
    throw std::invalid_argument("usage: qvac_grid_deepseek_chat_recipe_parity MODEL GOLDEN_JSON");
  const std::filesystem::path model = argv[1];
  const Json golden = qvac_grid::deepseek_recipe::parse_python_json(read_text(argv[2]));
  const std::string tokenizer_sha = qvac_grid::sha256_hex(read_text(model / "tokenizer.json"));
  if (tokenizer_sha != golden.find("tokenizer_sha256")->as_string())
    throw std::runtime_error("the checkpoint tokenizer differs from the one the golden file was "
                             "written with (tokenizer.json sha256 " + tokenizer_sha + ")");
  qvac_grid::NativeTokenizerManager tokenizer(model);
  const std::int64_t vocab_size = read_vocab_size(model);
  Failures failures;
  check_render(golden, model, tokenizer, vocab_size, failures);
  const std::size_t render_passed = failures.passed;
  check_parse(golden, model, tokenizer, vocab_size, failures);
  const std::size_t parsed_passed = failures.passed;
  check_text_detector(golden, failures);
  for (const auto &deviation : failures.deviations)
    std::cout << "RECORDED DEVIATION " << deviation << "\n";
  for (const auto &message : failures.messages) std::cout << "FAIL " << message << "\n";
  std::cout << "{\"render_passed\": " << render_passed
            << ", \"parse_passed\": " << parsed_passed - render_passed
            << ", \"text_detector_steps_passed\": " << failures.passed - parsed_passed
            << ", \"recorded_deviations\": " << failures.deviations.size()
            << ", \"failed\": " << failures.messages.size() << "}" << std::endl;
  return failures.messages.empty() ? 0 : 1;
}
