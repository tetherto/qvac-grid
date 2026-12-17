// Bind production transport symbols; this CPU probe never starts the server.
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main
#include "qvac_grid/models/glm5_next/glm5_next_serving_model_adapter.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "../../src/entrypoints/openai/protocol.h"
#include "qvac_grid/models/glm5_next/glm5_next_processor.h"
#include <iostream>
#include <iterator>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    const std::string wire(std::istreambuf_iterator<char>(std::cin), {});
    const auto input = json::parse(wire);
    const auto& root = input.object();
    if (argc == 2) {
      if (const auto* image=http_json::optional(root,"server_warmup")) {
        NativeTokenizerManager manager(argv[1]);
        const auto adapter=make_serving_model_adapter("Glm5NextForConditionalGeneration",argv[1]);
        const auto request=adapter->process_server_warmup_request(
            argv[1],manager,image->boolean());
        std::cout << "{\"input_ids\":[";
        for (std::size_t i=0;i<request.prompt_token_ids.size();++i) {
          if(i)std::cout<<',';std::cout<<request.prompt_token_ids[i];
        }
        std::cout << "],\"images\":[";
        for (std::size_t i=0;i<request.image_data.size();++i) {
          if(i)std::cout<<',';std::cout<<json::quote_string(request.image_data[i].url);
        }
        std::cout << "]}\n";return 0;
      }
      if (const auto* config=http_json::optional(root,"processor_fingerprint")) {
        std::cout << json::quote_string(glm5_next_processor_fingerprint(argv[1],*config,"auto")) << '\n';
        return 0;
      }
      Tokenizer tokenizer(argv[1]);
      if (const auto* texts = http_json::optional(root, "tokenize_texts")) {
        std::cout << '[';
        bool first_text = true;
        for (const auto& text : texts->array()) {
          if (!first_text) std::cout << ',';
          first_text = false;
          std::cout << '[';
          bool first = true;
          for (const auto id : tokenizer.encode(text.string())) {
            if (!first) std::cout << ',';
            first = false; std::cout << id;
          }
          std::cout << ']';
        }
        std::cout << "]\n";
        return 0;
      }
      if (const auto* text = http_json::optional(root, "tokenize_text")) {
        std::cout << '[';
        bool first = true;
        for (const auto id : tokenizer.encode(text->string())) {
          if (!first) std::cout << ',';
          first = false; std::cout << id;
        }
        std::cout << "]\n";
        return 0;
      }
      auto adapter = make_serving_model_adapter("Glm5NextForConditionalGeneration", argv[1]);
      NativeTokenizerManager manager(argv[1]);
      http::Request request;
      request.path = "/v1/chat/completions";
      request.body = wire;
      http::RequestCapabilities capabilities;
      capabilities.tokenize_only = true;
      capabilities.parsers = ChatParsers{"glm45", ""};
      const auto processed = http::parse_generation_request(request, manager, *adapter,
          "probe", 32768, 300000, capabilities);
      std::cout << '[' << json::quote_string(processed.prompt_text) << ",[";
      bool first = true;
      for (const auto id : processed.prompt_token_ids) {
        if (!first) std::cout << ',';
        first = false; std::cout << id;
      }
      std::cout << "]," << json::quote_string(processed.assistant_prefix) << "]\n";
    } else if (const auto* text = http_json::optional(root, "reasoning_text")) {
      const auto detector = [&] {
        return *make_reasoning_detector("glm45", http_json::optional_bool(root,"force_reasoning",false),
            http_json::optional_bool(root,"stream_reasoning",true),
            root.at("previous_content").string(), http_json::optional_bool(root,"force_nonempty_content",false));
      };
      auto stream = detector();
      auto whole = detector().detect_and_parse(text->string());
      std::string normal, reasoning;
      const auto width = root.at("chunk_size").integer();
      if (width <= 0) throw std::invalid_argument("chunk_size must be positive");
      for (std::size_t i = 0; i < text->string().size(); i += width) {
        const auto parsed = stream.parse_streaming_increment(std::string_view(text->string()).substr(i,width));
        normal += parsed.normal_text; reasoning += parsed.reasoning_text;
      }
      const auto tail = stream.finish(); normal += tail.normal_text; reasoning += tail.reasoning_text;
      std::cout << "[" << json::quote_string(whole.normal_text) << ',' << json::quote_string(whole.reasoning_text)
        << ',' << json::quote_string(normal) << ',' << json::quote_string(reasoning) << "]\n";
    } else {
      // Raw checkpoint render, separate from HTTP continuation normalization.
      const auto* clear = http_json::optional(root, "clear_thinking");
      const auto kwargs = clear ? "{\"clear_thinking\":" + std::string(clear->boolean() ? "true" : "false") + "}" : "{}";
      const auto rendered = TemplateManager(argv[1], "", kwargs).render(wire);
      if (argc > 2 && std::string_view(argv[2]) == "--template-ids") {
        std::cout << '[' << json::quote_string(rendered) << ",[";
        bool first = true;
        for (const auto id : Tokenizer(argv[1]).encode(rendered)) {
          if (!first) std::cout << ',';
          first = false; std::cout << id;
        }
        std::cout << "],\"\"]\n";
      } else std::cout << json::quote_string(rendered) << '\n';
    }
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
