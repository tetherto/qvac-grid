// Exercise the same admission helpers used by the production HTTP adapters.
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main

int main() {
  using namespace qvac_grid;
  using namespace qvac_grid::http;
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      const auto row = json::parse(line);
      const auto& kind = row.at("kind").string();
      if (kind == "chat_limit") {
        const auto limit = chat_output_limit(row.at("value").object());
        std::cout << (limit ? std::to_string(*limit) : "null") << '\n';
      } else if (kind == "openai_n") {
        std::cout << parse_openai_n(row.at("value")) << '\n';
      } else if (kind == "top_logprobs") {
        std::cout << parse_top_logprobs(row.at("value"), "top_logprobs", 100) << '\n';
      } else if (kind == "bias") {
        qvac_grid::http::GenerationRequest request;
        request.endpoint = EndpointKind::Generate;
        parse_sampling(row.at("value").object(), request, 100);
        std::cout << "true\n";
      } else if (kind == "logprob_start") {
        std::cout << parse_logprob_start_len(row.at("value"), row.at("enabled").boolean()) << '\n';
      } else throw std::invalid_argument("unknown target request probe");
    } catch (const std::exception&) { std::cout << "{\"error\":true}\n"; }
  }
}
