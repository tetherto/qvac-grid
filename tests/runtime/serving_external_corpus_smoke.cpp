#include "qvac_grid/entrypoints/serving_external_corpus.h"

#include <iostream>

namespace {
// Invalid HTTP envelopes must be rejected before scheduler/tokenizer dispatch.
class Runtime final : public qvac_grid::GenerationRuntime {
 public:
  qvac_grid::GenerationResult generate(std::string_view, std::uint32_t,
      qvac_grid::SamplingParameters) override { throw std::runtime_error("unexpected generate"); }
  qvac_grid::RequestId submit_token_ids(qvac_grid::GenerationRequest) override { throw std::runtime_error("unexpected submit"); }
  std::vector<qvac_grid::RequestId> submit_token_ids_batch(std::vector<qvac_grid::GenerationRequest>) override { throw std::runtime_error("unexpected batch submit"); }
  bool cancel(std::string_view) override { throw std::runtime_error("unexpected cancel"); }
  std::optional<qvac_grid::GenerationEvent> wait_event(std::chrono::milliseconds) override { throw std::runtime_error("unexpected event"); }
  qvac_grid::GenerationResult wait(std::string_view) override { throw std::runtime_error("unexpected wait"); }
  std::vector<qvac_grid::GenerationResult> generate_batch(std::vector<qvac_grid::GenerationRequest>) override { throw std::runtime_error("unexpected generate batch"); }
  qvac_grid::AddExternalCorpusReqOutput add_external_corpus(qvac_grid::AddExternalCorpusReqInput) override { throw std::runtime_error("unexpected add"); }
  qvac_grid::RemoveExternalCorpusReqOutput remove_external_corpus(std::string) override { throw std::runtime_error("unexpected remove"); }
};
}

int main() {
  try {
    Runtime runtime;
    const auto check = [&](std::string_view path, std::string_view request, std::string_view message) {
      const auto result = qvac_grid::serve_external_corpus(path, qvac_grid::json::parse(request), runtime);
      // Literal HTTP responses, including the JSON string type. A
      // const char* passed to Value otherwise selects its bool constructor.
      if (result.status != 400 || result.body.at("success").boolean() ||
          result.body.object().size() != 2 || !result.body.at("message").is_string() ||
          result.body.at("message").string() != message)
        throw std::runtime_error("external corpus HTTP validation differs from T");
    };
    check("/add_external_corpus", R"({"unknown_field":1})", "Unexpected keyword argument 'unknown_field'");
    for (const auto request : {"{}", R"({"corpus_id":null})", R"({"corpus_id":""})"})
      check("/remove_external_corpus", request, "corpus_id is required.");
    std::cout << "4 external corpus HTTP error responses match T\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
