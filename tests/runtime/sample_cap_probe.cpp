// Exercise production HTTP admission with CLI values transported to ranks.
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main

class SampleCapAdapter final : public qvac_grid::ServingModelAdapter {
 public:
  std::string_view architecture() const noexcept override { return "fixture"; }
  std::string render_chat(const std::vector<qvac_grid::ChatMessage>&,
      const qvac_grid::ChatTemplateOptions&) const override { return "ab"; }
};

int main(int argc, char** argv) {
  using namespace qvac_grid;
  if (argc != 2) return 2;
  NativeTokenizerManager tokenizer(argv[1]);
  SampleCapAdapter adapter;
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      const auto row = json::parse(line);
      std::vector<std::string> args{"probe", "--model", "fixture", "--artifacts", "fixture"};
      if (const auto* maximum = http::optional(row.object(), "maximum")) {
        args.push_back("--max-batch-reqs-per-http-req");
        args.push_back(http::json_text(*maximum));
      }
      std::vector<char*> pointers;
      for (auto& arg : args) pointers.push_back(arg.data());
      const auto options = deserialize_server_args(serialize_server_args(
          parse_server_args(static_cast<int>(pointers.size()), pointers.data())));
      http::RequestCapabilities caps;
      caps.max_batch_reqs_per_http_req = options.max_batch_reqs_per_http_req;
      http::Request request;
      request.path = row.at("path").string();
      request.body = std::string(*qvac_grid::http_json::raw_json_member(line, "body"));
      const auto result = http::parse_generation_request(
          request, tokenizer, adapter, "fixture", 8192, 4, caps);
      std::cout << "{\"n\":" << result.candidate_count
                << ",\"prompts\":" << std::max(std::size_t{1}, result.batch_items.size()) << "}\n";
    } catch (const std::invalid_argument&) {
      std::cout << "{\"error\":true}\n";
    } catch (const std::exception& error) {
      std::cerr << error.what() << '\n';
      return 1;
    }
  }
}
