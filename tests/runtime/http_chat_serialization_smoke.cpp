// CPU-only checks of the production serializers; no checkpoint or GPU.
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main
using namespace qvac_grid::http;
#include "qvac_grid/managers/finish_state.h"

namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void emit(std::string_view name, const std::string& value) {
  std::cout << "{\"name\":" << quoted_json(name)
            << ",\"value\":" << value << "}\n";
}
}

int main() {
  for (auto endpoint : {EndpointKind::Generate, EndpointKind::Completion, EndpointKind::ChatCompletion}) {
    GenerationRequest request;
    request.endpoint = endpoint;
    parse_sampling(qvac_grid::json::parse(R"({"min_tokens":5,"min_new_tokens":7,"stop_regex":["a[b-c]","ab$"]})").object(), request, 100);
    require(request.sampling.min_new_tokens == (endpoint == EndpointKind::Generate ? 7U : 5U),
            "OpenAI min_tokens and /generate min_new_tokens must use their upstream aliases");
    require(request.sampling.stop_regex_strs == std::vector<std::string>{"a[b-c]", "ab$"},
            "stop_regex lists must survive conversion");
  }
  qvac_grid::GenerationFinishReason grammar_abort;
  grammar_abort.kind = qvac_grid::GenerationFinishReasonKind::Abort;
  grammar_abort.message = "Grammar accept_token failed: invalid token";
  grammar_abort.status_code = 500;
  grammar_abort.err_type = "InternalServerError";
  emit("grammar_abort", finish_reason_json(make_finish_info(grammar_abort, 0, std::nullopt)));
  emit("fragment_bytes", bytes_json("\xe4\xbd"));
  emit("fragment_text", quoted_json("\xe4\xbd"));
  emit("complete_bytes", bytes_json("é"));
  for (bool report : {false, true}) {
    enable_cache_report = report;
    for (bool omit : {false, true})
      for (std::size_t reasoning : {0U, 2U})
        emit("usage_" + std::to_string(report) + "_" + std::to_string(omit) +
             "_" + std::to_string(reasoning), usage_json(5, 3, 0, reasoning, omit));
  }
  enable_cache_report = false;
  for (const std::string literal : {"null", "0", "42", "-1", "9007199254740993",
       "-9223372036854775808", "9223372036854775807", "9223372036854775808",
       "-9223372036854775809", "1.0", "1.5", "\"42\"", "true", "false", "[]", "{}"}) {
    GenerationRequest seed_request;
    try {
      parse_sampling(qvac_grid::json::parse("{\"sampling_seed\":" + literal + "}").object(),
                     seed_request, 100);
      emit("seed_" + literal, seed_request.sampling.seed
           ? quoted_json(std::to_string(*seed_request.sampling.seed)) : "null");
    } catch (const std::exception&) {
      emit("seed_" + literal, "false");
    }
  }
  for (const std::string literal : {"-9223372036854775808", "9223372036854775807",
                                  "9007199254740993"}) {
    const auto value = qvac_grid::json::parse(literal);
    require(serialize_json(value) == literal && json_text(value) == literal, "integer JSON must round-trip exactly");
  }
  const std::vector<std::string> tool_inputs = {
      R"({"type":"function","function":{"name":"get_weather","description":"Weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})",
      R"({"function":{"name":"weather"}})",
      R"({"function":{"parameters":{},"name":"weather","description":null,"strict":null}})",
      R"({"function":{"strict":false,"name":"weather","description":"Café"}})",
      R"({"function":{"name":"weather","strict":true,"defer_loading":null},"defer_loading":true})",
      R"({"function":{"defer_loading":false,"name":"weather"},"defer_loading":true})",
      R"({"function":{"unknown":"ignored","name":"weather","parameters":{"z":1,"a":2}}})",
      R"({"defer_loading":false,"function":{"defer_loading":null,"parameters":null,"strict":null,"name":"weather"}})",
      R"({"defer_loading":false,"function":{"defer_loading":true,"name":"weather","strict":false}})",
      R"({"function":{"parameters":{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"integer"}}},"strict":true,"description":"Météo","name":"weather"},"defer_loading":true})"};
  for (std::size_t i = 0; i < tool_inputs.size(); ++i) {
    const auto body = "{\"tools\":[" + tool_inputs[i] + "]}";
    const auto root = qvac_grid::json::parse(body);
    const auto tools = parse_function_tools(root.at("tools"), body);
    emit("tool_function_" + std::to_string(i), quoted_json(tools.at(0).function_schema_json));
    emit("tool_wrapper_" + std::to_string(i), quoted_json(tools.at(0).serialized_json));
  }
  const std::vector<std::string> texts = {"", " ", " 5", " 5,", " 5, ", " 5, 6",
                                        " 5, 6, 1", "é", "é🙂", "hello"};
  for (std::size_t i = 0; i < texts.size(); ++i)
    for (bool finished : {false, true})
      emit("stream_due_" + std::to_string(i) + "_" + std::to_string(finished),
           (finished || !qvac_grid::check_match_stop_str_prefix(
               texts[i], std::vector<std::string>{", 1", "é🙂", ""})) ? "true" : "false");
  for (std::size_t count : {0U, 1U, 3U, 19U, 1000U}) {
    emit("weight_metadata_" + std::to_string(count), weight_version_metadata_json(count));
    MetaInfo meta;
    // Cached-token details: no hit -> null; GPU-only fallback; mixed L2 hit.
    const auto details = [&] {
      return qvac_grid::json::parse(meta_info_json(meta)).at("cached_tokens_details");
    };
    require(details().is_null(), "cache miss tier details must be null");
    meta.cached_tokens = 12;
    require(serialize_json(details()) == R"({"device":12,"host":0})",
            "device-only cached prefix");
    meta.cached_tokens_device = 4;
    meta.cached_tokens_host = 8;
    require(serialize_json(details()) == R"({"device":4,"host":8})",
            "host cached prefix");
    // With a storage backend the L3 tier and the class name are always added.
    meta.storage_backend = "HiCacheFile";
    require(serialize_json(details()) ==
                R"({"device":4,"host":8,"storage":0,"storage_backend":"HiCacheFile"})",
            "storage backend without an L3 hit");
    meta.cached_tokens_host = 2;
    meta.cached_tokens_storage = 6;
    require(serialize_json(details()) ==
                R"({"device":4,"host":2,"storage":6,"storage_backend":"HiCacheFile"})",
            "L3 cached prefix");
    // PD decode: a prefill-side L3 hit without a local backend.
    meta.storage_backend.clear();
    require(serialize_json(details()) == R"({"device":4,"host":2,"storage":6})",
            "L3 hit without a local backend");
    meta.cached_tokens = meta.cached_tokens_device = meta.cached_tokens_host = 0;
    meta.cached_tokens_storage = 0;
    meta.completion_tokens = count;
    require(!qvac_grid::json::parse(meta_info_json(meta)).object().contains("weight_versions"),
            "unfinished stream omits weight spans");
    meta.finish = FinishInfo{};
    emit("weight_generate_" + std::to_string(count),
         serialize_json(qvac_grid::json::parse(meta_info_json(meta)).at("weight_versions")));
  }
  GenerationRequest request;
  request.request_id = "u2-chat";
  constexpr std::int64_t created = 1700000000;
  qvac_grid::ParsedAssistantOutput parsed;
  parsed.content = "Hello!";
  const auto message = chat_message_json(request, parsed);
  require(!qvac_grid::json::parse(message).object().contains("tool_calls"),
          "absent tool_calls must be omitted from messages");
  emit("message", message);

  // Repeated and unknown names still use the call ordinal, not the tool list.
  parsed.tool_calls = {{"get_weather", "{}"}, {"get_weather", "{}"},
                       {"unknown_tool", "{}"}};
  const auto calls = qvac_grid::json::parse(tool_calls_json(parsed));
  for (std::size_t i = 0; i < calls.array().size(); ++i)
    require(calls.array()[i].at("index").integer() == static_cast<std::int64_t>(i),
            "tool-call index must be the call ordinal");
  emit("message_tools", chat_message_json(request, parsed));

  const auto check_stream = [&](std::string_view name, const std::string& body) {
    require(qvac_grid::json::parse(body).at("created").integer() == created,
            "every stream chunk must retain the supplied creation timestamp");
    emit(name, body);
  };
  for (std::size_t index : {0U, 2U}) {
    ChatSseChunk chunk;
    chunk.index = index;
    chunk.role = "assistant";
    chunk.content = "";
    const auto prefix = std::to_string(index) + "_";
    check_stream(prefix + "role", chat_sse_chunk_json(request, "model", created, chunk));
    chunk.role.reset();
    chunk.content = "Hello!";
    check_stream(prefix + "content", chat_sse_chunk_json(request, "model", created, chunk));
    chunk.content.reset();
    chunk.reasoning_content = "Let me think.";
    check_stream(prefix + "reasoning", chat_sse_chunk_json(request, "model", created, chunk));
    FinishInfo finish;
    finish.type = FinishInfo::Type::Length;
    check_stream(prefix + "finish", chat_finish_chunk_json(request, "model", created, index, finish, false));
    const auto content = chat_pydantic_chunk_json(request, "model", created, index, "Sure.", {});
    require(!qvac_grid::json::parse(content).at("choices").array()[0]
                 .at("delta").object().contains("tool_calls"),
            "absent tool_calls must be omitted from stream deltas");
    check_stream(prefix + "tool_content", content);
    qvac_grid::ParsedToolCallDelta call{1, "get_weather", "{}"};
    check_stream(prefix + "tool", chat_pydantic_chunk_json(request, "model", created,
                 index, std::nullopt, stream_tool_call_json(call)));
  }
  check_stream("usage", chat_usage_chunk_json(request, "model", created, 5, 3, 0, 2));
  for (bool report : {false, true}) {
    enable_cache_report = report;
    for (std::size_t cached : {0U, 2U}) for (std::size_t reasoning : {0U, 2U}) {
      const auto name = "continuous_" + std::to_string(report) + "_" +
                        std::to_string(cached) + "_" + std::to_string(reasoning);
      const auto usage = continuous_usage_json(5, 3, cached, reasoning);
      ChatSseChunk chunk;
      chunk.content = "Hello!";
      chunk.usage = usage;
      check_stream(name, chat_sse_chunk_json(request, "model", created, chunk));
      check_stream(name + "_tool", chat_pydantic_chunk_json(
          request, "model", created, 0, "Hello!", {}, usage));
      check_stream(name + "_completion", completion_chunk_json(
          request, "model", created, 0, "Hello!", {}, nullptr,
          continuous_usage_json(5, 3, std::nullopt, reasoning)));
    }
  }
}
