// Production tool-schema parsing against goldens serialized by SGLang.
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main
using namespace qvac_grid::http;

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  std::ifstream input(argv[1]);
  if (!input) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: missing tool schema fixture " << argv[1] << '\n';
    return 0;
  }
  const std::string contents{std::istreambuf_iterator<char>(input), {}};
  const auto goldens = qvac_grid::json::parse(contents);
  for (const auto &item : goldens.object().at("cases").array()) {
    const auto &test = item.object();
    const std::string raw = test.at("raw_request").string();
    const auto request = qvac_grid::json::parse(raw);
    const auto tools = parse_function_tools(request.object().at("tools"), raw);
    if (tools.size() != 1 ||
        tools[0].function_schema_json != test.at("function_schema_json").string() ||
        tools[0].serialized_json != test.at("serialized_json").string())
      throw std::runtime_error("tool schema mismatch: " + test.at("name").string());
  }
  std::cout << "HTTP tool schema parity passed\n";
}
