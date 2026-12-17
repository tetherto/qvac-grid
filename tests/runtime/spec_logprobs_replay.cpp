#include "qvac_grid/speculative/target_runtime.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

#include <fstream>
#include <iostream>
#include <sstream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  if (argc != 2) return 77;
  try {
    const std::filesystem::path root(argv[1]);
    TorchCheckpoint tensors(root);
    std::ifstream file(root / "cases.json");
    std::stringstream contents; contents << file.rdbuf();
    const auto cases = json::parse(contents.str());
    std::size_t checks = 0;
    for (const auto& c : cases.array()) {
      const auto name = c.at("id").string();
      const auto load = [&](const char* key) { return tensors.load(name + "." + key); };
      const auto chain = c.object().count("chain_stride") ? c.at("chain_stride").integer() : 0;
      const auto logits = load("logits");
      const auto index = chain ? at::Tensor{} : load("accept_index");
      const auto temperatures = load("temperatures");
      const auto bs = chain ? logits.size(0) / chain : index.size(0);
      std::vector<ResolvedSamplingParameters> params(bs);
      std::vector<SamplingRow> rows;
      for (std::int64_t row = 0; row < bs; ++row) {
        params[row].top_k = c.at("sampled").boolean() && row % 2 == 0 ? 8 : 1;
        params[row].temperature = temperatures[row].item<float>();
        rows.push_back({&params[row]});
      }
      SamplingBatchInfo sampling(rows, logits.size(1), at::Device(at::kCPU), nullptr, false);
      ModelRunnerOutput result;
      result.logits_output.next_token_logits = logits.clone();
      if (chain)
        compute_spec_logprobs(result, load("predict"), chain, &sampling, c.at("top_k").integer());
      else
        compute_spec_logprobs(result, load("predict"), index, &sampling, c.at("top_k").integer());
      const auto compare = [&](const at::Tensor& actual, const char* key) {
        const auto expected = load(key);
        TORCH_CHECK(actual.sizes() == expected.sizes() &&
            (actual.is_floating_point() ? at::allclose(actual, expected, 1e-6, 1e-7)
                                       : at::equal(actual, expected)),
            "speculative logprobs differ from T: ", name, ".", key);
        ++checks;
      };
      compare(result.logits_output.next_token_logprobs, "expected");
      if (c.at("top_k").integer()) {
        compare(result.logits_output.next_token_top_logprobs_val, "top_values");
        compare(result.logits_output.next_token_top_logprobs_idx, "top_indices");
      }
      TORCH_CHECK(at::equal(result.logits_output.next_token_logits, logits),
          "logprob processing modified target logits");
    }
    std::cout << cases.array().size() << " speculative logprob cases / " << checks
              << " T tensor checks pass\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
