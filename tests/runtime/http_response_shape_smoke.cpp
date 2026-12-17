// Response-shape parity for the native HTTP server: every JSON body and SSE
// chunk builder in http_server.cpp is fed synthetic outputs and compared,
// key set and values, against goldens produced by SGLang's pydantic/msgspec
// response models, error response builder and HTTP error handlers. The
// goldens come from the generator kept in the comment at the bottom of this
// file; regenerate them when the reference changes.
//
// Usage: qvac_grid_http_response_shape_smoke MODEL_DIRECTORY
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main
using namespace qvac_grid::http;

#include <sys/socket.h>

namespace {

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

// CPU protocol fixture: exercise custom encoded IDs through shared media
// admission/processing. This is not a preprocessing or encoder oracle.
class CustomMediaAdapter final : public qvac_grid::ServingModelAdapter {
 public:
  std::string_view image_placeholder() const noexcept override { return "<image>"; }
  bool custom = true;
  mutable std::size_t calls = 0;
  std::string_view architecture() const noexcept override { return "custom-media-test"; }
  std::string render_chat(const std::vector<qvac_grid::ChatMessage>&,
                          const qvac_grid::ChatTemplateOptions&) const override {
    throw std::runtime_error("custom encoded prompt was rendered again");
  }
  std::optional<qvac_grid::ProcessedChatRequest> process_chat_request(
      const qvac_grid::ChatRequestView&) const override {
    ++calls;
    if (!custom) return std::nullopt;
    qvac_grid::ProcessedChatRequest result;
    result.prompt_token_ids = std::vector<std::uint32_t>{7, 2, 8};
    result.prompt_text = "custom encoded prompt";
    return result;
  }
};
class CustomMediaProcessor final : public qvac_grid::MultimodalProcessorModel {
 public:
  mutable std::vector<std::uint32_t> seen_ids;
  std::any decode(std::string_view bytes) const override { return std::string(bytes); }
  std::any decode_media(const qvac_grid::ImageData&,std::string_view bytes) const override { return decode(bytes); }
  std::vector<qvac_grid::MultimodalDataItem> prepare_artifact_batch(
      const std::vector<std::any>& media) const override {
    std::vector<qvac_grid::MultimodalDataItem> items;
    for (const auto& unused : media) {
      (void)unused;
      qvac_grid::MultimodalDataItem item;
      item.modality = "image"; item.set_hash(1234);
      item.feature = {"float32", {16, 1}, std::vector<std::byte>(64)};
      items.push_back(std::move(item));
    }
    return items;
  }
  qvac_grid::MultimodalProcessorOutput compose(const std::vector<std::uint32_t>& ids,
      std::vector<qvac_grid::MultimodalDataItem> items) const override {
    seen_ids = ids;
    require(ids == std::vector<std::uint32_t>({7, 2, 8}) && items.size() == 1,
            "custom prompt IDs/media changed before the normal processor");
    items.front().offsets = {{1, 16}};
    qvac_grid::MultimodalProcessorOutput result;
    result.im_token_id = 2;
    result.input_ids = {7}; result.input_ids.insert(result.input_ids.end(), 16, 2);
    result.input_ids.push_back(8); result.mm_items = std::move(items);
    result.padded_input_ids = qvac_grid::pad_mm_tokens(result.input_ids, result.mm_items);
    return result;
  }
};
void custom_chat_media_regression(qvac_grid::NativeTokenizerManager& tokenizer) {
  auto model = std::make_shared<CustomMediaProcessor>();
  qvac_grid::MultimodalProcessorOptions options;
  options.load = [](std::string_view url) { return std::string(url); };
  qvac_grid::MultimodalProcessor processor(options, model);
  CustomMediaAdapter adapter;
  Request input; input.path = "/v1/chat/completions";
  input.body = R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},{"type":"text","text":"Describe the image."}]}],"max_tokens":8,"temperature":0,"stream":false})";
  RequestCapabilities caps; caps.mm_processor = &processor; caps.parsers = qvac_grid::ChatParsers{};
  auto result = parse_generation_request(input, tokenizer, adapter, "custom-image", 8192, 200000, caps);
  require(result.image_data.size() == 1 && result.mm_inputs &&
              result.prompt_token_ids.size() == 18 && result.mm_inputs->mm_items.size() == 1 &&
              model->seen_ids == std::vector<std::uint32_t>({7, 2, 8}),
          "custom chat silently dropped media or bypassed the shared processor");
  require(result.image_data.front().url == "data:image/png;base64,AAAA",
          "custom chat changed the media envelope");
  caps.tokenize_only = true; caps.mm_processor = nullptr;
  result = parse_generation_request(input, tokenizer, adapter, "custom-tokenize", 8192, 200000, caps);
  require(result.prompt_token_ids == std::vector<std::uint32_t>({7, 2, 8}) && !result.mm_inputs,
          "tokenize-only custom IDs were expanded or rendered");
  caps.tokenize_only = false;
  // A text-only resolved configuration wins even if a processor/hook exists.
  caps.is_multimodal = false; caps.mm_processor = &processor;
  const auto before_text_only = adapter.calls;
  std::string text_only_error;
  try { (void)parse_generation_request(input, tokenizer, adapter, "text-only", 8192, 200000, caps); }
  catch (const std::invalid_argument& error) { text_only_error = error.what(); }
  require(text_only_error == "Model only supports text input; received unsupported content type 'image_url'." &&
              adapter.calls == before_text_only,
          "text-only media validation did not precede custom encoding/processing");
  caps.is_multimodal.reset();
  for (bool custom : {false, true}) {
    adapter.custom = custom;
    for (bool speculative : {false, true}) {
      caps.image_speculation = speculative; caps.mm_processor = speculative ? &processor : nullptr;
      const auto before = adapter.calls;
      bool rejected = false;
      try { (void)parse_generation_request(input, tokenizer, adapter, "refuse-media", 8192, 200000, caps); }
      catch (const std::invalid_argument& error) {
        rejected = std::string(error.what()).find(speculative ? "NEXTN/EAGLE" : "no qualified image") != std::string::npos;
      }
      require(rejected && adapter.calls == before,
              "custom/generic chat bypassed media capability/speculation refusal");
    }
  }
  // Model-owned prefill support admits the same media envelope for DSPARK;
  // the default capability above still rejects other speculative adapters.
  adapter.custom = true; caps.mm_processor = &processor; caps.image_speculation = true;
  caps.image_speculative_mode = qvac_grid::ImageSpeculativeMode::PrefillOnly;
  result = parse_generation_request(input, tokenizer, adapter, "image-dspark", 8192, 200000, caps);
  require(result.mm_inputs && result.prompt_token_ids.size()==18 && result.image_data.size()==1,
          "qualified speculative prefill bypassed shared chat media processing");
  input.path = "/generate";
  input.body = R"({"input_ids":[7,2,8],"image_data":"data:image/png;base64,AAAA","sampling_params":{"max_new_tokens":8,"temperature":0}})";
  result = parse_generation_request(input, tokenizer, adapter, "generate-image-dspark", 8192, 200000, caps);
  require(result.mm_inputs && result.prompt_token_ids.size()==18 && result.image_data.size()==1,
          "qualified speculative prefill bypassed shared generate media processing");
  input.body = R"({"input_ids":[[7,2,8],[7,2,8]],"video_data":[["first"],["second"]],"sampling_params":{"max_new_tokens":8,"temperature":0}})";
  auto videos = parse_generation_request(input, tokenizer, adapter, "generate-video-batch", 8192, 200000, caps);
  require(videos.batch_items.size()==2 && videos.batch_items[0].image_data.size()==1 &&
              videos.batch_items[0].image_data[0].modality=="video" &&
              videos.batch_items[0].image_data[0].url=="first" &&
              videos.batch_items[1].image_data[0].url=="second" &&
              videos.batch_items[0].mm_inputs && videos.batch_items[1].mm_inputs,
          "ordered video batch lost per-prompt media lists");
  input.body = R"({"input_ids":[7,2,8],"image_data":"data:image/png;base64,AAAA","sampling_params":{"max_new_tokens":8,"temperature":0}})";
  caps.image_speculative_mode = qvac_grid::ImageSpeculativeMode::Unsupported;
  bool generate_rejected=false;
  try { (void)parse_generation_request(input, tokenizer, adapter, "reject-generate-draft", 8192, 200000, caps); }
  catch (const std::invalid_argument&) { generate_rejected=true; }
  require(generate_rejected,"default speculative capability admitted generate image inputs");
  input.path = "/v1/chat/completions";
  caps.mm_processor = &processor; caps.image_speculation = false; adapter.custom = true;
  for (const std::string type : {"video_url", "audio_url", "input_audio"}) {
    input.body = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"" + type + "\"}]}]}";
    const auto before = adapter.calls;
    bool rejected = false;
    try { (void)parse_generation_request(input, tokenizer, adapter, "refuse-type", 8192, 200000, caps); }
    catch (const std::invalid_argument& error) { rejected = std::string(error.what()).find(type=="video_url" ? "requires video_url" : "video/audio") != std::string::npos; }
    require(rejected && adapter.calls == before, "custom hook admitted malformed video or unsupported audio");
  }
}

const char *const kGoldens = R"GOLD({"chat_abort":{"choices":[{"finish_reason":"abort","index":0,"logprobs":null,"matched_stop":null,"message":{"content":"He","reasoning_content":null,"role":"assistant"}}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","metadata":{"weight_version":"default","weight_versions":[{"version":"default","start":0,"end":2}]},"model":"native","object":"chat.completion","usage":{"completion_tokens":2,"prompt_tokens":5,"prompt_tokens_details":null,"reasoning_tokens":0,"total_tokens":7,"completion_tokens_details":null}},"chat_length":{"choices":[{"finish_reason":"length","index":0,"logprobs":null,"matched_stop":null,"message":{"content":"Hel","reasoning_content":null,"role":"assistant"}}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","metadata":{"weight_version":"default","weight_versions":[{"version":"default","start":0,"end":3}]},"model":"native","object":"chat.completion","usage":{"completion_tokens":3,"prompt_tokens":5,"prompt_tokens_details":null,"reasoning_tokens":0,"total_tokens":8,"completion_tokens_details":null}},"chat_logprobs":{"choices":[{"finish_reason":"stop","index":0,"logprobs":{"content":[{"bytes":[72,101],"logprob":-0.5,"token":"He","top_logprobs":[{"bytes":[72,101],"logprob":-0.5,"token":"He"},{"bytes":[72,97],"logprob":-1.5,"token":"Ha"}]},{"bytes":[108,108,111],"logprob":-0.25,"token":"llo","top_logprobs":[{"bytes":[108,108,111],"logprob":-0.25,"token":"llo"},{"bytes":[121],"logprob":-2.0,"token":"y"}]}]},"matched_stop":1,"message":{"content":"Hello","reasoning_content":null,"role":"assistant"}}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","metadata":{"weight_version":"default","weight_versions":[{"version":"default","start":0,"end":2}]},"model":"native","object":"chat.completion","usage":{"completion_tokens":2,"prompt_tokens":5,"prompt_tokens_details":null,"reasoning_tokens":0,"total_tokens":7,"completion_tokens_details":null}},"chat_reasoning_stopstr":{"choices":[{"finish_reason":"stop","index":0,"logprobs":null,"matched_stop":"\n\n","message":{"content":"Hello!","reasoning_content":"I think","role":"assistant"}}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","metadata":{"weight_version":"default","weight_versions":[{"version":"default","start":0,"end":3}]},"model":"native","object":"chat.completion","usage":{"completion_tokens":3,"prompt_tokens":5,"prompt_tokens_details":null,"reasoning_tokens":2,"total_tokens":8,"completion_tokens_details":{"reasoning_tokens":2}}},"chat_text_eos":{"choices":[{"finish_reason":"stop","index":0,"logprobs":null,"matched_stop":1,"message":{"content":"Hello!","reasoning_content":null,"role":"assistant"}}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","metadata":{"weight_version":"default","weight_versions":[{"version":"default","start":0,"end":3}]},"model":"native","object":"chat.completion","usage":{"completion_tokens":3,"prompt_tokens":5,"prompt_tokens_details":null,"reasoning_tokens":0,"total_tokens":8,"completion_tokens_details":null}},"chat_tool_calls":{"choices":[{"finish_reason":"tool_calls","index":0,"logprobs":null,"matched_stop":null,"message":{"content":"","reasoning_content":null,"role":"assistant","tool_calls":[{"function":{"arguments":"{\"city\": \"Rome\"}","name":"get_weather"},"id":"call_000000000000000000000000","index":0,"type":"function"}]}}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","metadata":{"weight_version":"default","weight_versions":[{"version":"default","start":0,"end":3}]},"model":"native","object":"chat.completion","usage":{"completion_tokens":3,"prompt_tokens":5,"prompt_tokens_details":null,"reasoning_tokens":0,"total_tokens":8,"completion_tokens_details":null}},"completion_length_logprobs":{"choices":[{"finish_reason":"length","index":0,"logprobs":{"text_offset":[-1,-1],"token_logprobs":[-0.5,-0.25],"tokens":["He","llo"],"top_logprobs":[{"Ha":-1.5,"He":-0.5},{"llo":-0.25,"y":-2.0}]},"matched_stop":null,"text":"Hello"}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","metadata":{"weight_version":"default","weight_versions":[{"version":"default","start":0,"end":2}]},"model":"native","object":"text_completion","usage":{"completion_tokens":2,"prompt_tokens":5,"prompt_tokens_details":null,"reasoning_tokens":0,"total_tokens":7,"completion_tokens_details":null}},"completion_stream_chunk":{"choices":[{"finish_reason":null,"index":0,"logprobs":null,"matched_stop":null,"text":"Hel"}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"text_completion","usage":null},"completion_stream_final":{"choices":[{"finish_reason":"stop","index":0,"logprobs":null,"matched_stop":"\n\n","text":"lo!"}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"text_completion","usage":null},"completion_stream_logprobs":{"choices":[{"finish_reason":null,"index":0,"logprobs":{"text_offset":[-1],"token_logprobs":[-0.5],"tokens":["He"],"top_logprobs":[{"Ha":-1.5,"He":-0.5}]},"matched_stop":null,"text":"He"}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"text_completion","usage":null},"completion_stream_usage":{"choices":[],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"text_completion","usage":{"completion_tokens":3,"prompt_tokens":5,"reasoning_tokens":0,"total_tokens":8}},"completion_text_eos":{"choices":[{"finish_reason":"stop","index":0,"logprobs":null,"matched_stop":1,"text":"Hello!"}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","metadata":{"weight_version":"default","weight_versions":[{"version":"default","start":0,"end":3}]},"model":"native","object":"text_completion","usage":{"completion_tokens":3,"prompt_tokens":5,"prompt_tokens_details":null,"reasoning_tokens":0,"total_tokens":8,"completion_tokens_details":null}},"error_400":{"body":{"code":400,"message":"bad thing","object":"error","param":null,"type":"BadRequestError"},"status":400},"error_500":{"body":{"code":500,"message":"Internal server error: boom","object":"error","param":null,"type":"InternalServerError"},"status":500},"error_503_httpexc":{"body":{"code":503,"message":"Request waiting timeout reached.","object":"error","param":null,"type":"503"},"status":503},"generate_error":{"error":{"message":"bad"}},"generate_final":{"meta_info":{"cached_tokens":0,"completion_tokens":3,"e2e_latency":0.5,"finish_reason":{"matched":1,"type":"stop"},"id":"0123456789abcdef0123456789abcdef","num_retractions":0,"prompt_tokens":5,"reasoning_tokens":0,"response_sent_to_client_ts":1700000000.5,"weight_version":"default","weight_versions":[{"version":"default","start":0,"end":3}],"cached_tokens_details":null},"output_ids":[11,12,13],"text":"Hello!"},"generate_stream_error":{"error":{"code":400,"message":"bad","retryable":false,"type":"invalid_request_error"}},"stream_content":{"choices":[{"delta":{"content":"Hel","reasoning_content":null},"finish_reason":null,"index":0,"logprobs":null,"matched_stop":null}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk"},"stream_content_logprobs":{"choices":[{"delta":{"content":"He","reasoning_content":null},"finish_reason":null,"index":0,"logprobs":{"content":[{"bytes":[72,101],"logprob":-0.5,"token":"He","top_logprobs":[{"bytes":[72,101],"logprob":-0.5,"token":"He"},{"bytes":[72,97],"logprob":-1.5,"token":"Ha"}]}]},"matched_stop":null}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk"},"stream_content_toolparser":{"choices":[{"delta":{"content":"Sure","reasoning_content":null,"role":null},"finish_reason":null,"index":0,"logprobs":null,"matched_stop":null}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk","usage":null},"stream_error_400":{"error":{"code":400,"message":"bad","object":"error","param":null,"type":"BadRequestError"}},"stream_error_503":{"error":{"code":503,"message":"Request waiting timeout reached.","object":"error","param":null,"type":"SERVICE_UNAVAILABLE"}},"stream_finish_abort":{"choices":[{"delta":{"reasoning_content":null},"finish_reason":"abort","index":0,"logprobs":null,"matched_stop":null}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk"},"stream_finish_eos":{"choices":[{"delta":{"reasoning_content":null},"finish_reason":"stop","index":0,"logprobs":null,"matched_stop":1}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk"},"stream_finish_length":{"choices":[{"delta":{"reasoning_content":null},"finish_reason":"length","index":0,"logprobs":null,"matched_stop":null}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk"},"stream_finish_str":{"choices":[{"delta":{"reasoning_content":null},"finish_reason":"stop","index":0,"logprobs":null,"matched_stop":"\n\n"}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk"},"stream_finish_tool_calls":{"choices":[{"delta":{"reasoning_content":null},"finish_reason":"tool_calls","index":0,"logprobs":null,"matched_stop":1}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk"},"stream_logprobs_only":{"choices":[{"delta":{"reasoning_content":null},"finish_reason":null,"index":0,"logprobs":{"content":[{"bytes":[72,101],"logprob":-0.5,"token":"He","top_logprobs":[{"bytes":[72,101],"logprob":-0.5,"token":"He"},{"bytes":[72,97],"logprob":-1.5,"token":"Ha"}]}]},"matched_stop":null}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk"},"stream_reasoning":{"choices":[{"delta":{"reasoning_content":"I th"},"finish_reason":null,"index":0,"logprobs":null,"matched_stop":null}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk"},"stream_role":{"choices":[{"delta":{"content":"","reasoning_content":null,"role":"assistant"},"finish_reason":null,"index":0,"logprobs":null,"matched_stop":null}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk"},"stream_tool_args":{"choices":[{"delta":{"content":null,"reasoning_content":null,"role":null,"tool_calls":[{"function":{"arguments":"{\"city\": \"Rome\"}","name":null},"id":null,"index":0,"type":"function"}]},"finish_reason":null,"index":0,"logprobs":null,"matched_stop":null}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk","usage":null},"stream_tool_first":{"choices":[{"delta":{"content":null,"reasoning_content":null,"role":null,"tool_calls":[{"function":{"arguments":"","name":"get_weather"},"id":"call_000000000000000000000000","index":0,"type":"function"}]},"finish_reason":null,"index":0,"logprobs":null,"matched_stop":null}],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk","usage":null},"stream_usage":{"choices":[],"created":1700000000,"id":"0123456789abcdef0123456789abcdef","model":"native","object":"chat.completion.chunk","usage":{"completion_tokens":3,"prompt_tokens":5,"prompt_tokens_details":null,"reasoning_tokens":2,"total_tokens":8,"completion_tokens_details":{"reasoning_tokens":2}}},"validation_error":{"code":400,"message":"msg","object":"error","param":null,"type":"Bad Request"}})GOLD";

// Fields whose values are per-request (uuid, timestamps, latency, tool-call
// ids): the key must be present with the right type, the value is free.
const std::unordered_set<std::string> kVolatile = {
    "id", "created", "e2e_latency", "response_sent_to_client_ts"};

std::string type_name(const qvac_grid::json::Value &value) {
  if (value.is_null())
    return "null";
  if (value.is_boolean())
    return "bool";
  if (value.is_number())
    return "number";
  if (value.is_string())
    return "string";
  if (value.is_array())
    return "array";
  return "object";
}

void compare(const qvac_grid::json::Value &expected, const qvac_grid::json::Value &actual,
             const std::string &path, std::vector<std::string> &differences) {
  if (type_name(expected) != type_name(actual)) {
    differences.push_back(path + ": expected " + type_name(expected) +
                          ", got " + type_name(actual));
    return;
  }
  if (expected.is_object()) {
    for (const auto &[key, value] : expected.object()) {
      const auto it = actual.object().find(key);
      if (it == actual.object().end()) {
        differences.push_back(path + ": missing key " + key);
        continue;
      }
      if (kVolatile.contains(key)) {
        if (type_name(value) != type_name(it->second))
          differences.push_back(path + "." + key + ": expected " +
                                type_name(value) + ", got " +
                                type_name(it->second));
        continue;
      }
      compare(value, it->second, path + "." + key, differences);
    }
    for (const auto &[key, value] : actual.object())
      if (!expected.object().contains(key))
        differences.push_back(path + ": unexpected key " + key);
    return;
  }
  if (expected.is_array()) {
    if (expected.array().size() != actual.array().size()) {
      differences.push_back(path + ": expected " +
                            std::to_string(expected.array().size()) +
                            " items, got " +
                            std::to_string(actual.array().size()));
      return;
    }
    for (std::size_t index = 0; index < expected.array().size(); ++index)
      compare(expected.array()[index], actual.array()[index],
              path + "[" + std::to_string(index) + "]", differences);
    return;
  }
  if (expected.is_string() && expected.string() != actual.string())
    differences.push_back(path + ": expected \"" + expected.string() +
                          "\", got \"" + actual.string() + "\"");
  else if (expected.is_number() && expected.number() != actual.number())
    differences.push_back(path + ": expected " +
                          serialize_json(expected) + ", got " +
                          serialize_json(actual));
  else if (expected.is_boolean() && expected.boolean() != actual.boolean())
    differences.push_back(path + ": boolean differs");
}

void expect_shape(const qvac_grid::json::Value &goldens, const std::string &name,
                  const std::string &actual_json) {
  const auto &expected = goldens.object().at(name);
  const qvac_grid::json::Value actual = qvac_grid::json::parse(actual_json);
  std::vector<std::string> differences;
  compare(expected, actual, name, differences);
  if (!differences.empty()) {
    std::string message = "shape mismatch for " + name + ":";
    for (const auto &difference : differences)
      message += "\n  " + difference;
    message += "\n  actual: " + actual_json;
    throw std::runtime_error(message);
  }
  std::cout << "ok " << name << std::endl;
}

// Reads every chunked-transfer frame currently buffered on `socket` and
// returns the SSE payloads (without "data: " and the trailing blank line).
std::vector<std::string> drain_sse(int socket) {
  std::string buffer;
  char chunk[65536];
  while (true) {
    const ssize_t count = ::recv(socket, chunk, sizeof(chunk), MSG_DONTWAIT);
    if (count <= 0)
      break;
    buffer.append(chunk, static_cast<std::size_t>(count));
  }
  std::vector<std::string> payloads;
  std::size_t cursor = 0;
  while (cursor < buffer.size()) {
    const std::size_t line_end = buffer.find("\r\n", cursor);
    require(line_end != std::string::npos, "truncated chunk size line");
    const std::size_t size =
        std::stoul(buffer.substr(cursor, line_end - cursor), nullptr, 16);
    cursor = line_end + 2;
    require(cursor + size + 2 <= buffer.size(), "truncated chunk body");
    std::string data = buffer.substr(cursor, size);
    cursor += size + 2;
    if (size == 0)
      break;
    require(data.starts_with("data: ") && data.ends_with("\n\n"),
            "SSE frame is not a data event: " + data);
    payloads.push_back(data.substr(6, data.size() - 8));
  }
  return payloads;
}

std::uint32_t single_token(qvac_grid::NativeTokenizerManager &tokenizer,
                           qvac_grid::NativeDetokenizerManager &detokenizer,
                           const std::string &text) {
  std::vector<std::uint32_t> ids = tokenizer.encode(text);
  const std::vector<std::uint32_t> bos =
      tokenizer.encode("<｜begin▁of▁sentence｜>");
  if (ids.size() > 1 && bos.size() == 1 && ids.front() == bos.front())
    ids.erase(ids.begin());
  require(ids.size() == 1 && detokenizer.decode(ids, false) == text,
          "'" + text + "' is not a single token of this tokenizer");
  return ids.front();
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2)
    throw std::invalid_argument("usage: MODEL_DIRECTORY");
  const qvac_grid::json::Value goldens = qvac_grid::json::parse(kGoldens);

  // Ill-formed UTF-8 in text becomes U+FFFD per maximal subpart, as Python's
  // bytes.decode("utf-8", "replace") and the tokenizer's from_utf8_lossy do.
  for (const auto &[raw, want] : std::vector<std::pair<std::string, std::string>>{
           {"ok \xc3\xa9", "ok \xc3\xa9"},              // well-formed
           {"a\xe4\xbd", "a\xef\xbf\xbd"},              // ends inside a character
           {"\xe4\xbd\xe4\xbd\xa0", "\xef\xbf\xbd\xe4\xbd\xa0"},
           {"\xff\x80", "\xef\xbf\xbd\xef\xbf\xbd"},    // never valid bytes
           {"\xed\xa0\x80", "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd"},  // surrogate
           {"\xf0\x9f\x98", "\xef\xbf\xbd"},            // 3 of 4 bytes
       }) {
    const std::string got = json_escape(raw);
    require(got == want, "json_escape UTF-8 replacement for " + std::to_string(raw.size()) +
                             "-byte input");
    (void)qvac_grid::json::parse("\"" + got + "\"");
  }
  require(bytes_json("\xe4\xbd") == "[228,189]",
          "chat logprob bytes of a partial character");

  qvac_grid::NativeTokenizerManager tokenizer(argv[1]);
  custom_chat_media_regression(tokenizer);
  qvac_grid::NativeDetokenizerManager detokenizer(argv[1]);
  auto adapter =
      qvac_grid::make_serving_model_adapter("DeepseekV4ForCausalLM", argv[1]);

  // TokenizerManager counts the EAGLE draft window at public admission.
  for (std::uint32_t width : {2u, 3u, 4u}) {
    RequestCapabilities caps;
    caps.num_reserved_tokens = width;
    Request input;
    input.path = "/generate";
    input.body = R"({"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":2}})";
    auto admitted = parse_generation_request(input, tokenizer, *adapter,
        "eagle-boundary", 5 + width, 200000, caps);
    require(admitted.max_new_tokens == 2, "valid EAGLE boundary rejected");
    bool rejected = false;
    try {
      (void)parse_generation_request(input, tokenizer, *adapter,
          "eagle-boundary", 4 + width, 200000, caps);
    } catch (const std::invalid_argument& error) {
      rejected = std::string(error.what()).find(
          "Requested token count exceeds") != std::string::npos;
    }
    require(rejected, "EAGLE reserved tokens omitted from admission");
  }

  // Required/named tools do not depend on --tool-call-parser. Exercise the
  // production request parser, grammar selection and both response parsers.
  RequestCapabilities no_parsers;
  no_parsers.parsers = qvac_grid::ChatParsers{};
  for (const std::string choice : {std::string("\"required\""),
       std::string(R"({"type":"function","function":{"name":"weather"}})")}) {
    Request input;
    input.path = "/v1/chat/completions";
    input.body = R"({"messages":[{"role":"user","content":"What is the weather in Rome?"}],"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},{"type":"function","function":{"name":"forecast","parameters":{"type":"object"}}}],"parallel_tool_calls":false,"max_tokens":64,"tool_choice":)" + choice + "}";
    auto parsed_request = parse_generation_request(input, tokenizer, *adapter,
        "json-tools", 32760, 200000, no_parsers);
    require(parsed_request.tools.size() == 2 &&
            parsed_request.sampling.constraint_kind == "json_schema" &&
            qvac_grid::json::parse(parsed_request.constraint).at("maxItems").integer() == 1,
            "parser-free required/named choices must retain tools and constrain a JSON array");
    if (parsed_request.tool_choice == GenerationRequest::ToolChoice::Named)
      require(parsed_request.prompt_text.find("forecast") == std::string::npos,
              "named choice must render only the selected tool in the prompt");
    const std::string output = R"([{"name":"weather","parameters":{"city":"Rome"}}])";
    const auto parsed_output = qvac_grid::parse_chat_output(output, parsed_request.tools,
        reasoning_parse_options(parsed_request), parsed_request.parsers);
    require(parsed_output.content == output && parsed_output.tool_calls.empty(),
            "parser-free JSON output must remain raw content, matching upstream");
    auto stream = qvac_grid::make_chat_stream_parser(parsed_request.tools,
        reasoning_parse_options(parsed_request), parsed_request.parsers);
    const auto first = stream->parse(output);
    const auto last = stream->finish();
    require(first.content == output && first.tool_calls.empty() &&
            last.tool_calls.empty() && !stream->has_tool_calls(),
            "parser-free stream must emit raw JSON content");
  }
  const std::string model = "native";
  const std::string rid = "0123456789abcdef0123456789abcdef";

  // uuid4().hex ids: 32 lowercase hex digits with version/variant bits.
  const std::string uuid = uuid4_hex();
  require(uuid.size() == 32 && uuid[12] == '4' &&
              std::string("89ab").find(uuid[16]) != std::string::npos &&
              uuid.find_first_not_of("0123456789abcdef") == std::string::npos,
          "uuid4_hex is not a uuid4 hex string");
  require(new_tool_call_id().starts_with("call_") &&
              new_tool_call_id().size() == 29,
          "tool call id is not call_ + 24 hex digits");

  GenerationRequest chat;
  chat.request_id = rid;
  chat.endpoint = EndpointKind::ChatCompletion;
  // The text reasoning and DSML tool-call parsers registered under the
  // DeepSeek V4 names (the response builders are model-independent).
  chat.parsers = {"deepseek-v4", "deepseekv4"};
  chat.prompt_token_ids.assign(5, 1);
  GenerationRequest completion = chat;
  completion.endpoint = EndpointKind::Completion;
  GenerationRequest generate = chat;
  generate.endpoint = EndpointKind::Generate;

  const auto choice_with = [&](std::string text, FinishInfo finish,
                               std::size_t completion_tokens,
                               std::size_t reasoning_tokens = 0) {
    ChoiceOutput choice;
    choice.result.text = std::move(text);
    choice.result.prompt_token_ids.assign(5, 1);
    choice.result.output_token_ids.assign(completion_tokens, 11);
    choice.visible_output_ids = choice.result.output_token_ids;
    choice.finish = std::move(finish);
    choice.completion_tokens = completion_tokens;
    choice.reasoning_tokens = reasoning_tokens;
    choice.e2e_latency = 0.5;
    return choice;
  };
  FinishInfo stop_eos;
  stop_eos.matched_token_id = 1;
  FinishInfo stop_str;
  stop_str.matched_string = "\n\n";
  FinishInfo length;
  length.type = FinishInfo::Type::Length;
  length.length = 3;
  FinishInfo abort;
  abort.type = FinishInfo::Type::Abort;
  abort.message = "Aborted";

  // Non-streaming chat completions.
  expect_shape(goldens, "chat_text_eos",
               openai_response_json({choice_with("Hello!", stop_eos, 3)},
                                    model, chat, detokenizer));
  GenerationRequest thinking_chat = chat;
  thinking_chat.force_reasoning = true;
  expect_shape(goldens, "chat_reasoning_stopstr",
               openai_response_json(
                   {choice_with("I think</think>Hello!", stop_str, 3, 2)},
                   model, thinking_chat, detokenizer));
  qvac_grid::FunctionTool task{"task", "{}", {{"tasks", "array"}}};
  qvac_grid::FunctionTool weather{"get_weather", "{}", {{"city", "string"}}};
  GenerationRequest tool_chat = chat;
  tool_chat.tools = {task, weather};
  expect_shape(goldens, "chat_tool_calls",
               openai_response_json(
                   {choice_with("<｜DSML｜tool_calls>\n"
                                "<｜DSML｜invoke name=\"get_weather\">\n"
                                "<｜DSML｜parameter name=\"city\" "
                                "string=\"true\">Rome</｜DSML｜parameter>\n"
                                "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
                                stop_eos, 3)},
                   model, tool_chat, detokenizer));
  expect_shape(goldens, "chat_length",
               openai_response_json({choice_with("Hel", length, 3)}, model,
                                    chat, detokenizer));
  expect_shape(goldens, "chat_abort",
               openai_response_json({choice_with("He", abort, 2)}, model,
                                    chat, detokenizer));

  // Logprobs: real single-token ids so the decoded token texts and bytes
  // match the golden's.
  const std::uint32_t he = single_token(tokenizer, detokenizer, "He");
  const std::uint32_t llo = single_token(tokenizer, detokenizer, "llo");
  const std::uint32_t ha = single_token(tokenizer, detokenizer, "Ha");
  const std::uint32_t y = single_token(tokenizer, detokenizer, "y");
  const qvac_grid::GenerationEvent::TokenLogprob first{he, -0.5F, {{he, -0.5F}, {ha, -1.5F}}};
  const qvac_grid::GenerationEvent::TokenLogprob second{llo, -0.25F, {{llo, -0.25F}, {y, -2.0F}}};
  GenerationRequest logprob_chat = chat;
  logprob_chat.return_logprobs = true;
  ChoiceOutput logprob_choice = choice_with("Hello", stop_eos, 2);
  logprob_choice.result.output_logprobs = {first, second};
  expect_shape(goldens, "chat_logprobs",
               openai_response_json({logprob_choice}, model, logprob_chat, detokenizer));

  // Streaming chat chunks (sse_utils.build_sse_content shapes).
  ChatSseChunk role;
  role.role = "assistant";
  role.content = "";
  expect_shape(goldens, "stream_role", chat_sse_chunk_json(chat, model, 1700000000, role));
  ChatSseChunk content;
  content.content = "Hel";
  expect_shape(goldens, "stream_content",
               chat_sse_chunk_json(chat, model, 1700000000, content));
  ChatSseChunk reasoning;
  reasoning.reasoning_content = "I th";
  expect_shape(goldens, "stream_reasoning",
               chat_sse_chunk_json(chat, model, 1700000000, reasoning));
  ChatSseChunk content_logprobs;
  content_logprobs.content = "He";
  content_logprobs.logprobs = chat_logprobs_json({first}, detokenizer);
  expect_shape(goldens, "stream_content_logprobs",
               chat_sse_chunk_json(chat, model, 1700000000, content_logprobs));
  ChatSseChunk logprobs_only;
  logprobs_only.logprobs = chat_logprobs_json({first}, detokenizer);
  expect_shape(goldens, "stream_logprobs_only",
               chat_sse_chunk_json(chat, model, 1700000000, logprobs_only));
  expect_shape(goldens, "stream_finish_eos",
               chat_finish_chunk_json(chat, model, 1700000000, 0, stop_eos, false));
  expect_shape(goldens, "stream_finish_str",
               chat_finish_chunk_json(chat, model, 1700000000, 0, stop_str, false));
  expect_shape(goldens, "stream_finish_length",
               chat_finish_chunk_json(chat, model, 1700000000, 0, length, false));
  expect_shape(goldens, "stream_finish_tool_calls",
               chat_finish_chunk_json(chat, model, 1700000000, 0, stop_eos, true));
  expect_shape(goldens, "stream_finish_abort",
               chat_finish_chunk_json(chat, model, 1700000000, 0, abort, true));
  // Tool-call path chunks (pydantic ChatCompletionStreamResponse shapes).
  expect_shape(goldens, "stream_tool_first",
               chat_pydantic_chunk_json(
                   chat, model, 1700000000, 0, std::nullopt,
                   stream_tool_call_json({0, std::string("get_weather"), ""})));
  expect_shape(goldens, "stream_tool_args",
               chat_pydantic_chunk_json(
                   chat, model, 1700000000, 0, std::nullopt,
                   stream_tool_call_json({0, std::nullopt, "{\"city\": \"Rome\"}"})));
  expect_shape(goldens, "stream_content_toolparser",
               chat_pydantic_chunk_json(chat, model, 1700000000, 0, std::string("Sure"), {}));
  expect_shape(goldens, "stream_usage",
               chat_usage_chunk_json(chat, model, 1700000000, 5, 3, 0, 2));

  // Error bodies.
  expect_shape(goldens, "error_400",
               "{\"status\":400,\"body\":" +
                   openai_error_json(400, "bad thing", "BadRequestError") + "}");
  expect_shape(goldens, "error_500",
               "{\"status\":500,\"body\":" +
                   openai_error_json(500, "Internal server error: boom",
                                     "InternalServerError") +
                   "}");
  expect_shape(goldens, "error_503_httpexc",
               "{\"status\":503,\"body\":" +
                   openai_error_json(503, "Request waiting timeout reached.",
                                     "503") +
                   "}");
  expect_shape(goldens, "stream_error_503",
               streaming_error_json(503, "Request waiting timeout reached.",
                                    http_status_name(503)));
  expect_shape(goldens, "stream_error_400",
               streaming_error_json(400, "bad", "BadRequestError"));
  expect_shape(goldens, "validation_error",
               openai_error_json(400, "msg", http_status_phrase(400)));
  expect_shape(goldens, "generate_error", generate_error_json("bad"));
  expect_shape(goldens, "generate_stream_error",
               generate_stream_error_json(400, "bad"));

  // Completions.
  expect_shape(goldens, "completion_text_eos",
               openai_response_json({choice_with("Hello!", stop_eos, 3)},
                                    model, completion, detokenizer));
  GenerationRequest logprob_completion = completion;
  logprob_completion.return_logprobs = true;
  ChoiceOutput completion_logprob_choice = choice_with("Hello", length, 2);
  completion_logprob_choice.result.output_logprobs = {first, second};
  expect_shape(goldens, "completion_length_logprobs",
               openai_response_json({completion_logprob_choice}, model,
                                    logprob_completion, detokenizer));
  expect_shape(goldens, "completion_stream_chunk",
               completion_chunk_json(completion, model, 1700000000, 0, "Hel",
                                     {}, nullptr));
  expect_shape(goldens, "completion_stream_final",
               completion_chunk_json(completion, model, 1700000000, 0, "lo!",
                                     {}, &stop_str));
  expect_shape(goldens, "completion_stream_logprobs",
               completion_chunk_json(completion, model, 1700000000, 0, "He",
                                     completion_logprobs_json({first},
                                                              detokenizer),
                                     nullptr));
  expect_shape(goldens, "completion_stream_usage",
               completion_usage_chunk_json(completion, model, 1700000000, 5,
                                           3, 0, 0));

  // /generate.
  ChoiceOutput generate_choice = choice_with("Hello!", stop_eos, 3);
  generate_choice.result.output_token_ids = {11, 12, 13};
  // Only the text is stop-trimmed; output_ids keep the matched stop token.
  generate_choice.visible_output_ids = {11, 12};
  expect_shape(goldens, "generate_final",
               generate_response_json(generate_choice, generate, detokenizer));

  // finalize_choice: matched-stop trimming plus the scheduler's
  // reasoning/completion counters.
  const std::uint32_t eos = single_token(tokenizer, detokenizer, "<｜end▁of▁sentence｜>");
  const std::vector<std::uint32_t> think_end = tokenizer.encode("</think>");
  require(think_end.size() == 1, "</think> is not a single token");
  require(
      stream_visible_output_token_ids({he, llo, eos}, std::nullopt, false,
                                      {}, detokenizer) ==
              std::vector<std::uint32_t>{he, llo} &&
          stream_visible_output_token_ids({he, llo, eos}, std::nullopt, true,
                                          {eos}, detokenizer) ==
              std::vector<std::uint32_t>{he, llo, eos} &&
          stream_visible_output_token_ids({he, llo}, std::nullopt, false,
                                          {eos}, detokenizer) ==
              std::vector<std::uint32_t>{he, llo},
      "pending speculative EOS must be hidden before terminal metadata");
  {
    qvac_grid::GenerationResult result;
    result.output_token_ids = {he, think_end.front(), llo, eos};
    result.finish_reason = qvac_grid::GenerationFinishReason{
        qvac_grid::GenerationFinishReasonKind::Stop, eos, {}};
    GenerationRequest request = thinking_chat;
    request.think_end_ids = think_end;
    const ChoiceOutput finished =
        finalize_choice(result, request, detokenizer, std::nullopt, 0, {});
    require(finished.visible_output_ids ==
                    std::vector<std::uint32_t>{he, think_end.front(), llo} &&
                finished.completion_tokens == 4 &&
                finished.reasoning_tokens == 2 &&
                finished.finish.type == FinishInfo::Type::Stop &&
                finished.finish.matched_token_id == eos &&
                finished.result.text == "He</think>llo",
            "finalize_choice EOS trimming/counters differ from upstream");
    GenerationRequest keep = request;
    keep.no_stop_trim = true;
    const ChoiceOutput kept =
        finalize_choice(result, keep, detokenizer, std::nullopt, 0, {});
    require(kept.visible_output_ids.size() == 4,
            "no_stop_trim must keep the matched stop token");
    const ChoiceOutput by_string = finalize_choice(
        result, request, detokenizer, std::string("\n\n"), 2, "He");
    require(by_string.completion_tokens == 2 &&
                by_string.reasoning_tokens == 2 &&
                by_string.finish.matched_string == "\n\n" &&
                by_string.result.text == "He",
            "finalize_choice stop-string handling differs from upstream");
    require(reasoning_token_count({he, llo}, think_end) == 2 &&
                reasoning_token_count({he, llo}, {}) == 0,
            "reasoning_token_count differs from Req.update_reasoning_tokens");
    qvac_grid::GenerationFinishReason timeout{
        qvac_grid::GenerationFinishReasonKind::Abort, std::nullopt,
        "Request running timeout reached."};
    const FinishInfo aborted = make_finish_info(timeout, 1, std::nullopt);
    require(finish_reason_json(aborted) ==
                "{\"type\":\"abort\",\"message\":\"Request running timeout "
                "reached.\",\"status_code\":503,\"err_type\":null}",
            "timeout abort finish_reason differs from FINISH_ABORT.to_json");
    qvac_grid::GenerationFinishReason cancelled{
        qvac_grid::GenerationFinishReasonKind::Abort, std::nullopt, ""};
    require(finish_reason_json(make_finish_info(cancelled, 1, std::nullopt)) ==
                "{\"type\":\"abort\",\"message\":\"Aborted\","
                "\"status_code\":null,\"err_type\":null}",
            "graceful abort finish_reason differs from FINISH_ABORT()");
  }

  // Streaming chat step ordering through a socket pair: reasoning chunk
  // (carrying the step's logprobs), then content, then tool calls, then a
  // standalone logprobs chunk when nothing else carried them.
  int pair[2];
  require(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0, "socketpair");
  // The last step of a stream that stopped: the parsers flush.
  ChoiceOutput stopped;
  stopped.finish.type = FinishInfo::Type::Stop;
  {
    auto json_chat = tool_chat;
    json_chat.parsers = {};
    json_chat.tool_choice = GenerationRequest::ToolChoice::Required;
    ChatStreamOutput parser = make_chat_stream_output(json_chat);
    const std::string text = R"([{"name":"get_weather","parameters":{"city":"Rome"}}])";
    write_chat_stream_step(pair[0], json_chat, model, 1700000000, 0, parser,
                           text, {}, &stopped, chat_logprobs_json({first}, detokenizer));
    const auto payloads = drain_sse(pair[1]);
    require(payloads.size() == 1, "JSON content and logprobs must share one chunk");
    const auto chunk = qvac_grid::json::parse(payloads[0]);
    const auto &choice = chunk.at("choices").array().front();
    require(choice.at("delta").at("content").string() == text &&
            !choice.at("delta").object().contains("tool_calls") &&
            !choice.at("delta").object().contains("role") &&
            choice.at("logprobs").is_object() && !chunk.object().contains("usage"),
            "parser-free required stream must use the plain content SSE shape");
  }

  {
    ChatStreamOutput parser = make_chat_stream_output(thinking_chat);
    write_chat_stream_step(pair[0], thinking_chat, model, 1700000000, 0, parser,
                           "I think</think>Sure", {}, &stopped,
                           chat_logprobs_json({first}, detokenizer));
    const auto payloads = drain_sse(pair[1]);
    require(payloads.size() == 2, "expected reasoning + content chunks");
    const auto reasoning_chunk = qvac_grid::json::parse(payloads[0]);
    const auto content_chunk = qvac_grid::json::parse(payloads[1]);
    const auto &reasoning_choice = reasoning_chunk.object().at("choices").array().front().object();
    const auto &content_choice = content_chunk.object().at("choices").array().front().object();
    require(reasoning_choice.at("delta").object().at("reasoning_content").string() == "I think" &&
                reasoning_choice.at("logprobs").is_object() &&
                content_choice.at("delta").object().at("content").string() == "Sure" &&
                content_choice.at("logprobs").is_null() &&
                !content_chunk.object().contains("usage"),
            "plain chat stream step differs from _generate_stream_content");
  }
  {
    ChatStreamOutput parser = make_chat_stream_output(tool_chat);
    write_chat_stream_step(
        pair[0], tool_chat, model, 1700000000, 0, parser,
        "Sure<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n"
        "<｜DSML｜parameter name=\"city\" string=\"true\">Rome"
        "</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        {}, &stopped, chat_logprobs_json({first}, detokenizer));
    const auto payloads = drain_sse(pair[1]);
    require(payloads.size() >= 3,
            "expected content, tool-call and logprobs chunks, got " +
                std::to_string(payloads.size()));
    const auto content_chunk = qvac_grid::json::parse(payloads.front());
    const auto &content_choice = content_chunk.object().at("choices").array().front().object();
    require(content_choice.at("delta").object().at("content").string() == "Sure" &&
                !content_choice.at("delta").object().contains("tool_calls") &&
                content_chunk.object().at("usage").is_null(),
            "tool-parser content chunk differs from _process_tool_call_stream");
    bool named = false;
    std::string arguments;
    for (std::size_t index = 1; index + 1 < payloads.size(); ++index) {
      const auto chunk = qvac_grid::json::parse(payloads[index]);
      const auto &calls = chunk.object().at("choices").array().front().object()
                              .at("delta").object().at("tool_calls").array();
      require(calls.size() == 1, "one tool call per chunk");
      const auto &call = calls.front().object();
      const auto &function = call.at("function").object();
      if (!function.at("name").is_null()) {
        require(!named && call.at("id").is_string() &&
                    function.at("name").string() == "get_weather",
                "first tool-call chunk must carry id and name");
        named = true;
      } else {
        require(call.at("id").is_null(), "argument deltas carry a null id");
      }
      arguments += function.at("arguments").string();
    }
    require(named && arguments == "{\"city\": \"Rome\"}",
            "streamed tool-call arguments differ from upstream: " + arguments);
    const auto flush = qvac_grid::json::parse(payloads.back());
    const auto &flush_choice = flush.object().at("choices").array().front().object();
    require(flush_choice.at("logprobs").is_object() &&
                !flush_choice.at("delta").object().contains("content") &&
                flush_choice.at("delta").object().at("reasoning_content").is_null(),
            "standalone logprobs flush differs from _generate_stream_content");
  }
  ::close(pair[0]);
  ::close(pair[1]);
  std::cout << "http response shapes match upstream" << std::endl;
  return 0;
}

// Golden generator (run in the reference virtualenv; paste the printed JSON
// into kGoldens):
//
//   import json, time
//   from fastapi.encoders import jsonable_encoder
//   from sglang.srt.entrypoints.openai.protocol import *
//   from sglang.srt.entrypoints.openai.sse_utils import build_sse_content
//   from sglang.srt.entrypoints.openai.usage_processor import UsageProcessor
//   from sglang.srt.entrypoints.openai.utils import to_openai_style_logprobs
//   from sglang.srt.utils.weight_versions import build_endpoint_weight_version_metadata
//
//   RID = "0123456789abcdef0123456789abcdef"
//   MODEL = "native"
//   CREATED = 1700000000
//   out = {}
//   def meta(finish, prompt=5, completion=3, reasoning=0, cached=0, **extra):
//       m = {"id": RID, "finish_reason": finish, "prompt_tokens": prompt,
//            "weight_version": "default", "num_retractions": 0,
//            "reasoning_tokens": reasoning, "completion_tokens": completion,
//            "cached_tokens": cached, "cached_tokens_details": None, "e2e_latency": 0.5}
//       m.update(extra)
//       return m
//
//   def chat_response(ret, *, reasoning=None, tool_calls=None, text, logprobs=None, finish):
//       usage = UsageProcessor.calculate_response_usage(ret, n_choices=1)
//       choice = ChatCompletionResponseChoice(
//           index=0,
//           message=ChatMessage(role="assistant", content=text if text else "",
//                               tool_calls=tool_calls,
//                               reasoning_content=reasoning if reasoning else None),
//           logprobs=logprobs,
//           finish_reason=finish["type"] if finish else None,
//           matched_stop=finish["matched"] if finish and "matched" in finish else None,
//       )
//       resp = ChatCompletionResponse(id=ret[0]["meta_info"]["id"], created=CREATED, model=MODEL,
//                                     choices=[choice], usage=usage,
//                                     metadata=build_endpoint_weight_version_metadata(ret[0]["meta_info"]))
//       return jsonable_encoder(resp)
//
//   stop_eos = {"type": "stop", "matched": 1}
//   stop_str = {"type": "stop", "matched": "\n\n"}
//   length = {"type": "length", "length": 3}
//   abort = {"type": "abort", "message": "Aborted", "status_code": None, "err_type": None}
//
//   out["chat_text_eos"] = chat_response([{"text": "Hello!", "meta_info": meta(stop_eos)}], text="Hello!", finish=dict(stop_eos))
//   out["chat_reasoning_stopstr"] = chat_response([{"text": "x", "meta_info": meta(stop_str, reasoning=2)}], reasoning="I think", text="Hello!", finish=dict(stop_str))
//   tc = [ToolCall(id="call_000000000000000000000000", index=0, function=FunctionResponse(name="get_weather", arguments='{"city": "Rome"}'))]
//   fr = dict(stop_eos); fr["type"] = "tool_calls"; fr["matched"] = None
//   out["chat_tool_calls"] = chat_response([{"text": "", "meta_info": meta(stop_eos)}], text="", tool_calls=tc, finish=fr)
//   out["chat_length"] = chat_response([{"text": "Hel", "meta_info": meta(length)}], text="Hel", finish=dict(length))
//   out["chat_abort"] = chat_response([{"text": "He", "meta_info": meta(abort, completion=2)}], text="He", finish=dict(abort))
//   lp = to_openai_style_logprobs(output_token_logprobs=[(-0.5, 11, "He"), (-0.25, 12, "llo")],
//                                 output_top_logprobs=[[(-0.5, 11, "He"), (-1.5, 13, "Ha")], [(-0.25, 12, "llo"), (-2.0, 14, "y")]])
//   from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
//   toks = OpenAIServingChat._process_logprobs_tokens(None, lp, use_token_index=True)
//   out["chat_logprobs"] = chat_response([{"text": "Hello", "meta_info": meta(stop_eos, completion=2)}], text="Hello", finish=dict(stop_eos), logprobs=ChoiceLogprobs(content=toks))
//
//   # streaming chat (msgspec path)
//   def sse(**kw):
//       s = build_sse_content(chunk_id=RID, created=CREATED, model=MODEL, index=0, **kw)
//       assert s.startswith("data: ") and s.endswith("\n\n")
//       return json.loads(s[6:])
//   out["stream_role"] = sse(role="assistant", content="")
//   out["stream_content"] = sse(content="Hel")
//   out["stream_reasoning"] = sse(reasoning_content="I th")
//   stoks = OpenAIServingChat._process_logprobs_tokens(None, to_openai_style_logprobs(output_token_logprobs=[(-0.5, 11, "He")], output_top_logprobs=[[(-0.5, 11, "He"), (-1.5, 13, "Ha")]]), use_token_index=False)
//   out["stream_content_logprobs"] = sse(content="He", logprobs=ChoiceLogprobs(content=stoks).model_dump())
//   out["stream_logprobs_only"] = sse(logprobs=ChoiceLogprobs(content=stoks).model_dump())
//   out["stream_finish_eos"] = sse(finish_reason="stop", matched_stop=1)
//   out["stream_finish_str"] = sse(finish_reason="stop", matched_stop="\n\n")
//   out["stream_finish_length"] = sse(finish_reason="length", matched_stop=None)
//   out["stream_finish_tool_calls"] = sse(finish_reason="tool_calls", matched_stop=1)
//   out["stream_finish_abort"] = sse(finish_reason="abort", matched_stop=None)
//
//   def pyd_chunk(delta):
//       c = ChatCompletionStreamResponse(id=RID, created=CREATED, choices=[ChatCompletionResponseStreamChoice(index=0, delta=delta, finish_reason=None)], model=MODEL)
//       return json.loads(c.model_dump_json())
//   out["stream_tool_first"] = pyd_chunk(DeltaMessage(tool_calls=[ToolCall(id="call_000000000000000000000000", index=0, function=FunctionResponse(name="get_weather", arguments=""))]))
//   out["stream_tool_args"] = pyd_chunk(DeltaMessage(tool_calls=[ToolCall(id=None, index=0, function=FunctionResponse(name=None, arguments='{"city": "Rome"}'))]))
//   out["stream_content_toolparser"] = pyd_chunk(DeltaMessage(content="Sure"))
//   usage = UsageProcessor.calculate_streaming_usage({0: 5}, {0: 2}, {0: 3}, cached_tokens={0: 0}, n_choices=1)
//   out["stream_usage"] = json.loads(ChatCompletionStreamResponse(id=RID, created=CREATED, choices=[], model=MODEL, usage=usage).model_dump_json())
//
//   # errors
//   from sglang.srt.entrypoints.openai.serving_base import OpenAIServingBase
//   class B(OpenAIServingBase):
//       def __init__(self): pass
//       def _request_id_prefix(self): return ""
//       def _convert_to_internal_request(self, *a): pass
//   b = B()
//   r = b.create_error_response("bad thing")
//   out["error_400"] = {"status": r.status_code, "body": json.loads(r.body)}
//   r = b.create_error_response("Internal server error: boom", err_type="InternalServerError", status_code=500)
//   out["error_500"] = {"status": r.status_code, "body": json.loads(r.body)}
//   r = b.create_error_response("Request waiting timeout reached.", err_type="503", status_code=503)
//   out["error_503_httpexc"] = {"status": r.status_code, "body": json.loads(r.body)}
//   out["stream_error_503"] = json.loads(b.create_streaming_error_response("Request waiting timeout reached.", "SERVICE_UNAVAILABLE", 503))
//   out["stream_error_400"] = json.loads(b.create_streaming_error_response("bad"))
//   from http import HTTPStatus
//   err = ErrorResponse(message="msg", type=HTTPStatus.BAD_REQUEST.phrase, code=HTTPStatus.BAD_REQUEST.value)
//   out["validation_error"] = err.model_dump()
//   out["generate_error"] = {"error": {"message": "bad"}}
//   out["generate_stream_error"] = {"error": {"message": "bad", "type": "invalid_request_error", "code": 400, "retryable": False}}
//
//   # completions
//   def completion_response(ret, text, finish, logprobs=None):
//       usage = UsageProcessor.calculate_response_usage(ret, n_choices=1)
//       choice = CompletionResponseChoice(index=0, text=text, logprobs=logprobs,
//           finish_reason=finish["type"] if finish else None,
//           matched_stop=finish["matched"] if finish and "matched" in finish else None)
//       resp = CompletionResponse(id=RID, model=MODEL, created=CREATED, choices=[choice], usage=usage,
//                                 metadata=build_endpoint_weight_version_metadata(ret[0]["meta_info"]))
//       return jsonable_encoder(resp)
//   out["completion_text_eos"] = completion_response([{"text": "Hello!", "meta_info": meta(stop_eos)}], "Hello!", dict(stop_eos))
//   out["completion_length_logprobs"] = completion_response([{"text": "Hello", "meta_info": meta(length, completion=2)}], "Hello", dict(length), logprobs=lp)
//   def completion_chunk(text, finish, logprobs=None):
//       choice = CompletionResponseStreamChoice(index=0, text=text, logprobs=logprobs,
//           finish_reason=finish["type"] if finish else None,
//           matched_stop=finish["matched"] if finish and "matched" in finish else None)
//       c = CompletionStreamResponse(id=RID, created=CREATED, object="text_completion", choices=[choice], model=MODEL)
//       return json.loads(c.model_dump_json())
//   out["completion_stream_chunk"] = completion_chunk("Hel", None)
//   out["completion_stream_final"] = completion_chunk("lo!", dict(stop_str))
//   out["completion_stream_logprobs"] = completion_chunk("He", None, logprobs=to_openai_style_logprobs(output_token_logprobs=[(-0.5, 11, "He")], output_top_logprobs=[[(-0.5, 11, "He"), (-1.5, 13, "Ha")]]))
//   cu = UsageProcessor.calculate_streaming_usage({0: 5}, {0: 0}, {0: 3}, cached_tokens={0: 0}, n_choices=1)
//   out["completion_stream_usage"] = json.loads(CompletionStreamResponse(id=RID, created=CREATED, choices=[], model=MODEL, usage=cu).model_dump_json(exclude_none=True))
//   # /generate finished output (non-stream) and stream chunk
//   out["generate_final"] = {"text": "Hello!", "output_ids": [11, 12, 13], "meta_info": meta(stop_eos, response_sent_to_client_ts=1700000000.5)}
//   print(json.dumps(out, indent=1, ensure_ascii=False))
