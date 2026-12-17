#include "qvac_grid/entrypoints/openai/serving_tokenize.h"
#include "qvac_grid/entrypoints/serving_engine.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <fstream>
#include <iostream>
#include <unistd.h>

namespace {
// The model's vocab_size (the differential's model_config.vocab_size): larger
// than the fixture tokenizer's four entries, as checkpoints pad it.
constexpr std::int64_t vocab_size = 131072;

void fixture(const std::filesystem::path& path) {
  std::filesystem::create_directories(path);
  std::ofstream(path / "config.json") << R"({"model_type":"test","architectures":["TestModel"],"vision_config":{}})";
  std::ofstream(path / "tokenizer_config.json") << R"({"model_max_length":1000000000000000019884624838656})";
  std::ofstream(path / "tokenizer.json") << R"({"version":"1.0","truncation":null,"padding":null,"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{N}|[^\\s]+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]},"post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<s>","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],"pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"<s>":{"id":"<s>","ids":[3],"tokens":["<s>"]}}},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"added_tokens":[{"id":3,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0,"b":1,"c":2,"<s>":3},"merges":[]}})";
}
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
}

int main(int argc, char** argv) {
  std::filesystem::path owned;
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--fixture") {
      fixture(argv[2]); return 0;
    }
    if (argc == 2) {
      qvac_grid::Tokenizer tokenizer(argv[1]);
      qvac_grid::OpenAIServingTokenize serving(tokenizer, argv[1], 128, vocab_size);
      std::string line;
      while (std::getline(std::cin, line)) {
        try {
          const auto request = qvac_grid::json::parse(line);
          if (request.at("operation").string() == "model_info") {
            qvac_grid::ServerArgs args;
            args.model_path = argv[1];
            for (const auto& [key, value] : request.at("request").object()) {
              if (key == "served_model_name") args.served_model_name = value.string();
              else if (key == "reasoning_parser") args.reasoning_parser = value.string();
              else if (key == "tool_call_parser") args.tool_call_parser = value.string();
            }
            std::cout << qvac_grid::model_info_json(args) << '\n';
            continue;
          }
          const bool tokenize = request.at("operation").string() == "tokenize";
          const auto body = request.object().contains("raw_body")
              ? qvac_grid::parse_tokenize_body(request.at("raw_body").string(), tokenize)
              : request.at("request");
          std::cout << (tokenize
              ? serving.tokenize(body, [](const auto& body) {
                  if (const auto it = body.object().find("test_chat_error"); it != body.object().end())
                    throw std::invalid_argument(it->second.string());
                  return std::vector<std::uint32_t>{3, 0, 1};
                })
              : serving.detokenize(body)) << '\n';
        } catch (const qvac_grid::ServingTokenizeError& error) {
          // Serialize the handler's structured error for the differential
          // probe without linking socket or generation-stream dispatch.
          std::cout << qvac_grid::http_json::serialize_json(qvac_grid::json::Value(
              qvac_grid::json::Value::Object{
                  {"object", qvac_grid::json::Value(std::string("error"))},
                  {"message", qvac_grid::json::Value(std::string(error.what()))},
                  {"type", qvac_grid::json::Value(error.type)},
                  {"param", qvac_grid::json::Value()},
                  {"code", qvac_grid::json::Value(std::int64_t{error.status})}})) << '\n';
        } catch (const std::exception& error) {
          std::cout << "{\"error\":" << qvac_grid::json::quote_string(error.what()) << "}\n";
        }
      }
      return 0;
    }
    owned = std::filesystem::current_path() / ("serving_tokenize_" + std::to_string(::getpid()));
    fixture(owned);
    qvac_grid::Tokenizer tokenizer(owned);
    qvac_grid::OpenAIServingTokenize serving(tokenizer, owned, 128, vocab_size);
    const auto chat = [](const auto&) { return std::vector<std::uint32_t>{3, 0, 1}; };
    require(serving.tokenize(qvac_grid::json::parse(R"({"prompt":"ab"})"), chat) ==
        R"({"tokens":[3,0,1],"count":3,"max_model_len":128})", "BOS / sentinel context fallback");
    require(serving.tokenize(qvac_grid::json::parse(R"({"prompt":["ab","", "c"],"add_special_tokens":false})"), chat) ==
        R"({"tokens":[[0,1],[],[2]],"count":[2,0,1],"max_model_len":128})", "batch prompt");
    require(serving.tokenize(qvac_grid::json::parse(R"({"messages":[{"role":"user","content":"ab"}]})"), chat) ==
        R"({"tokens":[3,0,1],"count":3,"max_model_len":128})", "chat processor");
    require(serving.detokenize(qvac_grid::json::parse(R"({"tokens":[[3,0,1],[],[2]]})")) ==
        R"({"text":["ab","","c"]})", "batched decode / skip default");
    require(serving.detokenize(qvac_grid::json::parse(R"({"tokens":[3,0],"skip_special_tokens":false})")) ==
        R"({"text":"<s>a"})", "keep special tokens");
    require(serving.detokenize(qvac_grid::json::parse(R"({"tokens":[]})")) == R"({"text":""})", "empty decode");
    require(serving.detokenize(qvac_grid::json::parse(R"({"tokens":[true,"  +2.00 ",0.0]})")) ==
        R"({"text":"bca"})", "non-strict integer coercion");
    require(serving.detokenize(qvac_grid::json::parse(R"({"tokens":[131071]})")) ==
        R"({"text":""})", "ID inside the model vocabulary but not the tokenizer's");
    // Generation output decodes through the same call: a sampled padding row
    // (an ID past the tokenizer's entries) adds nothing, as in tokenizers.
    require(tokenizer.decode(std::vector<std::uint32_t>{0, 131071, 4, 1}) == "ab",
        "generation decode drops IDs without a vocabulary entry");
    for (const auto* tokens : {R"([-1])", R"([0,131072])", R"([[0],[1,131072]])"}) {
      try {
        (void)serving.detokenize(qvac_grid::json::parse(std::string(R"({"tokens":)") + tokens + "}"));
        throw std::runtime_error("out-of-vocabulary token ID was accepted");
      } catch (const qvac_grid::ServingTokenizeError& error) {
        const std::string id = std::string_view(tokens) == "[-1]" ? "-1" : "131072";
        require(error.status == 400 && error.type == "BadRequestError" &&
            error.what() == "Invalid input: token id " + id +
                " is out of vocabulary; valid range is [0, 131072).",
            "upstream out-of-vocabulary error");
      }
    }
    int calls = 0;
    const auto abort = [&](std::string_view id, bool all) {
      ++calls;
      require(all || id == "known", "abort rid");
    };
    for (const auto body : {"{}", R"({"rid":null})", R"({"rid":""})"})
      qvac_grid::serve_abort_request(qvac_grid::json::parse(body), abort);
    require(calls == 0, "empty rid must not abort all");
    qvac_grid::serve_abort_request(qvac_grid::json::parse(R"({"rid":"known"})"), abort);
    qvac_grid::serve_abort_request(qvac_grid::json::parse(R"({"abort_all":true})"), abort);
    require(calls == 2, "targeted and all aborts");
    qvac_grid::ServerArgs args;
    args.model_path = owned;
    args.served_model_name = "served";
    const auto info = qvac_grid::json::parse(qvac_grid::model_info_json(args));
    require(info.at("served_model_name").string() == "served" && info.at("has_image_understanding").boolean(), "model info");
    std::filesystem::remove_all(owned);
    std::cout << "serving_tokenize=pass\n";
    return 0;
  } catch (const std::exception& error) {
    if (!owned.empty()) std::filesystem::remove_all(owned);
    std::cerr << error.what() << '\n';
    return 1;
  }
}
