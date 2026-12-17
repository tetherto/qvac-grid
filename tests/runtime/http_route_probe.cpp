// Exercise the production socket dispatcher with a CPU-only engine. In
// particular an auth refusal must precede flush/load/state side effects.
#define main qvac_grid_server_entry_main
#include "../../src/entrypoints/http_server.cpp"
#undef main

namespace {
class Runtime final : public qvac_grid::GenerationRuntime {
public:
  int calls = 0;
  std::vector<qvac_grid::LoadSnapshot> get_loads() const override {
    qvac_grid::LoadSnapshot load;
    load.max_total_num_tokens = 8192; load.max_running_requests = 8;
    return {load};
  }
  std::optional<qvac_grid::FlushCacheResult> flush_cache(double) override {
    ++calls; return qvac_grid::FlushCacheResult{true, ""};
  }
  void abort_request(std::string_view, bool) override { ++calls; }
  qvac_grid::GenerationResult generate(std::string_view, std::uint32_t,
      qvac_grid::SamplingParameters) override { throw std::runtime_error("unexpected generation"); }
  qvac_grid::RequestId submit_token_ids(qvac_grid::GenerationRequest) override {
    throw std::runtime_error("unexpected submission");
  }
  std::vector<qvac_grid::RequestId> submit_token_ids_batch(std::vector<qvac_grid::GenerationRequest>) override {
    throw std::runtime_error("unexpected submission");
  }
  bool cancel(std::string_view) override { ++calls; return true; }
  std::optional<qvac_grid::GenerationEvent> wait_event(std::chrono::milliseconds timeout) override {
    std::this_thread::sleep_for(timeout); return std::nullopt;
  }
  qvac_grid::GenerationResult wait(std::string_view) override { throw std::runtime_error("unexpected wait"); }
  std::vector<qvac_grid::GenerationResult> generate_batch(std::vector<qvac_grid::GenerationRequest>) override {
    throw std::runtime_error("unexpected generation");
  }
};
class Adapter final : public qvac_grid::ServingModelAdapter {
public:
  std::string_view architecture() const noexcept override { return "fixture"; }
  std::string render_chat(const std::vector<qvac_grid::ChatMessage>&,
      const qvac_grid::ChatTemplateOptions&) const override { return "ab"; }
};
} // namespace

int main(int argc, char** argv) {
  using namespace qvac_grid::http;
  try {
    if (argc != 2) throw std::invalid_argument("fixture directory required");
    qvac_grid::NativeTokenizerManager tokenizer(argv[1]);
    qvac_grid::NativeDetokenizerManager detokenizer(argv[1]);
    Runtime runtime;
    Adapter adapter;
    RuntimeEventRouter router(runtime);
    HttpMetrics metrics;
    std::string line;
    while (std::getline(std::cin, line)) {
      const auto row = qvac_grid::json::parse(line);
      qvac_grid::ServerArgs args;
      args.model_path = argv[1]; args.context_length = 128;
      args.served_model_name = "org/model";
      args.enable_metrics = true;
      for (const auto key : {"api_key", "admin_api_key"})
        if (!row.at(key).is_null())
          (std::string_view(key) == "api_key" ? args.api_key : args.admin_api_key) = row.at(key).string();
      Request request;
      request.method = row.at("method").string(); request.path = row.at("path").string();
      request.body = row.object().contains("body") ? row.at("body").string() : "{}";
      request.headers["content-type"] = "application/json";
      if (!row.at("authorization_header").is_null())
        request.headers["authorization"] = row.at("authorization_header").string();
      int sockets[2];
      if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets)) throw std::runtime_error("socketpair");
      const auto before = runtime.calls;
      handle_connection(sockets[0], ReceivedRequest{std::move(request), {}}, args.served_model_name,
          args, tokenizer, detokenizer, adapter, nullptr, runtime, router, metrics, 4);
      ::close(sockets[0]);
      std::string response;
      char bytes[8192];
      for (ssize_t n; (n = ::read(sockets[1], bytes, sizeof(bytes))) > 0;)
        response.append(bytes, static_cast<std::size_t>(n));
      ::close(sockets[1]);
      const auto split = response.find("\r\n\r\n");
      if (split == response.npos) throw std::runtime_error("incomplete HTTP response");
      const int status = std::stoi(response.substr(9, 3));
      if ((status == 401 || status == 403) && runtime.calls != before)
        throw std::runtime_error("unauthorized engine side effect");
      std::cout << "{\"status\":" << status << ",\"body\":" <<
          qvac_grid::json::quote_string(response.substr(split + 4)) << "}\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
