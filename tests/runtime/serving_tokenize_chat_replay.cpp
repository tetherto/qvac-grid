#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main

// Drive the actual HTTP conversion and model serving adapter without loading
// weights or starting a scheduler. One request and response per line.
int main(int argc, char** argv) {
  using namespace qvac_grid;
  if (argc != 2 || !std::filesystem::exists(std::filesystem::path(argv[1]) / "tokenizer.json")) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: a checkpoint tokenizer is required\n";
    return 0;
  }
  try {
    NativeTokenizerManager tokenizer(argv[1]);
    const auto config = json::parse([&] {
      std::ifstream in(std::filesystem::path(argv[1]) / "config.json");
      return std::string(std::istreambuf_iterator<char>(in), {});
    }());
    const auto architecture = config.at("architectures").array().front().string();
    auto adapter = make_serving_model_adapter(architecture, argv[1]);
    ServerArgs args;
    args.model_path = argv[1];
    args.context_length = 8192;
    std::string line;
    while (std::getline(std::cin, line)) {
      http::Request request;
      request.path = "/v1/tokenize";
      request.body = line;
      const auto response = http::serve_tokenize(request, tokenizer, *adapter, args, "tokenize",
                                                 http::read_vocab_size(argv[1]));
      std::cout << response.body << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
