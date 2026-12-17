// Bind the production HTTP transport symbols used by serving_base, as in the
// existing chat serialization replay. The renamed entry point is never run.
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main
#include "qvac_grid/models/glm5_next/glm5_next_runtime_config.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_model_adapter.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"

// CPU-only production conversion and backend preflight; no engine or CUDA.
class Adapter final : public qvac_grid::ServingModelAdapter {
 public:
  std::string_view architecture() const noexcept override { return "fixture"; }
  std::string render_chat(const std::vector<qvac_grid::ChatMessage>&,
                          const qvac_grid::ChatTemplateOptions&) const override { return "ab"; }
};

int main(int argc, char** argv) {
  using namespace qvac_grid;
  if (argc != 2) return 2;
  NativeTokenizerManager tokenizer(argv[1]);
  Adapter adapter;
  std::string line;
  while (std::getline(std::cin, line)) {
    const auto input = json::parse(line);
    const auto path = input.at("path").string();
    try {
      if (path == "glm") {
        RuntimeBackendArgs args;
        args.moe_runner_backend = input.at("backend").string();
        args.enforce_disable_flashinfer_allreduce_fusion = input.at("fusion").boolean();
        validate_glm5_next_backend_args(args);
      } else if (path == "kv") {
        // The resolved KV dtype of a target (ModelOpt KV algorithm) or of an
        // unquantized draft (no quantization config).
        const auto& algorithm = input.at("algorithm");
        ModelOptFp8Config quant(true, algorithm.is_null() ? std::nullopt
            : std::optional<std::string>(algorithm.string()), {}, {});
        const auto dtype = qwen3_5_kv_cache_dtype(input.at("dtype").string(),
            input.at("modelopt").boolean() ? &quant : nullptr);
        std::cout << "{\"status\":200,\"body\":\""
                  << (dtype == at::kFloat8_e4m3fn ? "fp8_e4m3"
                      : dtype == at::kBFloat16    ? "bf16"
                                                  : "other")
                  << "\"}\n";
        continue;
      } else {
        http::Request request;
        request.path = path;
        request.body = http::json_text(input.at("body"));
        const auto parsed = http::parse_generation_request(request, tokenizer, adapter,
            "fixture", 8192, 4);
        if (parsed.prompt_token_ids.empty()) throw std::runtime_error("empty fixture prompt");
      }
      std::cout << "{\"status\":200,\"body\":null}\n";
    } catch (const std::invalid_argument& error) {
      std::cout << "{\"status\":400,\"body\":" << (path == "/generate"
          ? http::generate_error_json(error.what())
          : http::openai_error_json(400, error.what(), "BadRequestError")) << "}\n";
    }
  }
}
