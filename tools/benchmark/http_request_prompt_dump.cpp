// Exercise the production HTTP request parser without starting CUDA workers.
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main
using namespace qvac_grid::http;

int main(int argc, char** argv) {
  if (argc != 3) throw std::invalid_argument("usage: MODEL REQUEST_JSON");
  std::ifstream input(argv[2]);
  Request request;
  request.method = "POST";
  request.path = "/v1/chat/completions";
  request.body.assign(std::istreambuf_iterator<char>(input), {});
  qvac_grid::NativeTokenizerManager tokenizer(argv[1]);
  // QVAC_GRID_ARCHITECTURE selects another serving adapter (default DeepSeek V4).
  const char* architecture = std::getenv("QVAC_GRID_ARCHITECTURE");
  auto adapter = qvac_grid::make_serving_model_adapter(
      architecture != nullptr && *architecture != '\0' ? architecture : "DeepseekV4ForCausalLM",
      argv[1]);
  // QVAC_GRID_REASONING_PARSER / QVAC_GRID_TOOL_CALL_PARSER stand in for
  // --reasoning-parser / --tool-call-parser (unset: detected as the server
  // detects an omitted flag).
  RequestCapabilities capabilities;
  const char* reasoning_parser = std::getenv("QVAC_GRID_REASONING_PARSER");
  const char* tool_call_parser = std::getenv("QVAC_GRID_TOOL_CALL_PARSER");
  const auto selection = qvac_grid::select_chat_parsers(
      reasoning_parser != nullptr ? reasoning_parser : "",
      tool_call_parser != nullptr ? tool_call_parser : "",
      [&] { return qvac_grid::chat_parser_detection_inputs(argv[1], *adapter, false); });
  capabilities.parsers = qvac_grid::ChatParsers{selection.reasoning_parser, selection.tool_call_parser};
  // The server's --context-length default; QVAC_GRID_CONTEXT_LENGTH overrides it so
  // parity tests can exercise the context validation messages.
  std::uint32_t context_length = 131072;
  if (const char* value = std::getenv("QVAC_GRID_CONTEXT_LENGTH");
      value != nullptr && *value != '\0')
    context_length = parse_unsigned(value, "QVAC_GRID_CONTEXT_LENGTH",
                                    std::numeric_limits<std::uint32_t>::max());
  GenerationRequest parsed;
  try {
    adapter->validate_parsers(capabilities.parsers->reasoning_parser,
                              capabilities.parsers->tool_call_parser);
    parsed = parse_generation_request(request, tokenizer, *adapter, "prompt-parity",
                                      context_length, read_vocab_size(argv[1]),
                                      capabilities);
  } catch (const std::invalid_argument& error) {
    // The server answers these with HTTP 400; report them as data so parity
    // tests can assert on rejection without parsing stderr.
    std::cout << "{\"error\":\"" << json_escape(error.what()) << "\"}" << std::endl;
    return 0;
  }
  qvac_grid::Tokenizer decoder(argv[1]);
  const auto quoted = [](const std::string& text) {
    return "\"" + json_escape(text) + "\"";
  };
  std::cout << "{\"text\":" << quoted(parsed.prompt_text)
            << ",\"decoded_text\":" << quoted(decoder.decode(parsed.prompt_token_ids))
            << ",\"input_ids\":[";
  for (std::size_t i = 0; i < parsed.prompt_token_ids.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << parsed.prompt_token_ids[i];
  }
  std::cout << "],\"constraint\":" << (parsed.constraint.empty() ? "null" : parsed.constraint)
            << ",\"thinking\":" << (parsed.prompt_thinking ? "true" : "false")
            << ",\"reasoning_effort\":"
            << (parsed.reasoning_effort.empty() ? "null" : quoted(parsed.reasoning_effort))
            << ",\"token_output_parser\":" << (parsed.output_parser ? "true" : "false")
            << ",\"assistant_prefix\":"
            << (parsed.assistant_prefix.empty() ? "null" : quoted(parsed.assistant_prefix))
            << ",\"tools_parsed\":" << parsed.tools.size()
            // Resolved request knobs the parity tests compare against SGLang's
            // request resolution.
            << ",\"max_new_tokens\":" << parsed.max_new_tokens
            << ",\"max_new_tokens_requested\":"
            << (parsed.requested_max_new_tokens
                    ? std::to_string(*parsed.requested_max_new_tokens)
                    : "null")
            << ",\"skip_special_tokens\":" << (parsed.skip_special_tokens ? "true" : "false")
            << ",\"require_reasoning\":"
            << (parsed.sampling.require_reasoning ? "true" : "false")
            << ",\"force_reasoning\":" << (parsed.force_reasoning ? "true" : "false")
            << ",\"no_stop_trim\":" << (parsed.no_stop_trim ? "true" : "false")
            << ",\"return_logprobs\":" << (parsed.return_logprobs ? "true" : "false")
            << ",\"top_logprobs\":" << parsed.top_logprobs
            << ",\"stop\":" << parsed.sampling.stop_strs.size()
            << ",\"context_length\":" << context_length
            << "}" << std::endl;
}
