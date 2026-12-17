// Replays tools/upstream_reference/vocab_parallel_differential.py's cases
// through VocabParallelEmbedding / ParallelLMHead: the same shard indices,
// padded size and quant method, byte-identical parameters after loading, and
// for embeddings the same local-shard lookup.
//
//   vocab_parallel_replay <harness output directory>

#include "qvac_grid/utils/json.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace qvac_grid;

namespace {

std::unique_ptr<QuantizationConfig> config_of(const std::string& method) {
  if (method == "modelopt_fp8")
    return std::make_unique<ModelOptFp8Config>(true, std::nullopt, std::vector<std::string>{},
                                               PackedModulesMapping{});
  if (method == "modelopt_fp4")
    return std::make_unique<ModelOptFp4Config>(true, std::nullopt, 16, std::vector<std::string>{},
                                               PackedModulesMapping{});
  return nullptr;
}

bool same_bytes(const at::Tensor& a, const at::Tensor& b) {
  return a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
         at::equal(a.contiguous().view(at::kByte), b.contiguous().view(at::kByte));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: vocab_parallel_replay <harness output directory>\n";
    return 2;
  }
  try {
    const std::filesystem::path directory = argv[1];
    std::ifstream file(directory / "cases.json");
    std::stringstream text;
    text << file.rdbuf();
    const auto cases = json::parse(text.str());
    TorchCheckpoint tensors(directory);
    std::vector<std::string> failures;
    std::int64_t compared = 0;
    for (const auto& c : cases.array()) {
      const auto id = std::to_string(c.at("id").integer());
      const auto group = std::to_string(c.at("group").integer());
      const auto method = c.at("method").string();
      const auto config = config_of(method);
      VocabParallelOptions options;
      options.params_dtype = at::kBFloat16;
      if (!c.at("org_num_embeddings").is_null())
        options.org_num_embeddings = c.at("org_num_embeddings").integer();
      options.quant_config = config.get();
      const bool lm_head = c.at("kind").string() == "lm_head";
      options.prefix = lm_head ? "lm_head" : "embed_tokens";
      options.tp_group = {c.at("tp_rank").integer(), c.at("tp_size").integer()};
      const auto num = c.at("num_embeddings").integer();
      const auto dim = c.at("dim").integer();
      std::unique_ptr<VocabParallelEmbedding> layer;
      std::string error;
      try {
        if (lm_head) layer = std::make_unique<ParallelLMHead>(num, dim, options);
        else layer = std::make_unique<VocabParallelEmbedding>(num, dim, options);
      } catch (const std::exception& raised) {
        error = raised.what();
      }
      const bool upstream_raised = c.object().count("construct_error") > 0;
      if (upstream_raised != !error.empty()) {
        failures.push_back("case " + id + ": construction " +
                           (error.empty() ? "succeeded, upstream raised" : "raised: " + error));
        continue;
      }
      if (!layer) continue;
      const auto& s = layer->shard_indices();
      const std::vector<std::int64_t> indices{
          s.padded_org_vocab_start_index, s.padded_org_vocab_end_index,
          s.padded_added_vocab_start_index, s.padded_added_vocab_end_index,
          s.org_vocab_start_index, s.org_vocab_end_index,
          s.added_vocab_start_index, s.added_vocab_end_index};
      std::vector<std::int64_t> expected;
      for (const auto& value : c.at("shard_indices").array()) expected.push_back(value.integer());
      if (indices != expected) failures.push_back("case " + id + ": shard indices differ");
      if (layer->num_embeddings_padded() != c.at("num_embeddings_padded").integer())
        failures.push_back("case " + id + ": num_embeddings_padded differs");
      if (std::string(layer->quant_method().name()) != c.at("quant_method").string())
        failures.push_back("case " + id + ": method " + std::string(layer->quant_method().name()) +
                           ", upstream " + c.at("quant_method").string());
      for (const auto& name : layer->parameter_names()) {
        auto& data = layer->param(name).data;
        if (data.scalar_type() == at::kByte) data.fill_(249);
        else data.fill_(-7.0);
      }
      for (const auto& name : c.at("loads").array()) {
        auto& param = layer->param(name.string());
        param.weight_loader(param, tensors.load("in." + group + "." + name.string()), {});
      }
      std::vector<std::string> upstream_names;
      for (const auto& name : c.at("params").array()) upstream_names.push_back(name.string());
      std::sort(upstream_names.begin(), upstream_names.end());
      if (upstream_names != layer->parameter_names()) {
        failures.push_back("case " + id + ": parameter names differ");
        continue;
      }
      for (const auto& name : upstream_names) {
        ++compared;
        if (!same_bytes(layer->param(name).data, tensors.load("out." + id + "." + name)))
          failures.push_back("case " + id + ": " + name + " differs");
      }
      if (!lm_head) {
        ++compared;
        if (!same_bytes(layer->forward(tensors.load("ids." + group)),
                        tensors.load("lookup." + id)))
          failures.push_back("case " + id + ": embedding lookup differs");
      }
    }
    for (const auto& failure : failures) std::cout << "FAIL " << failure << '\n';
    std::cout << cases.array().size() << " cases, " << compared << " tensors compared, "
              << failures.size() << " failures\n";
    return failures.empty() ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "vocab_parallel_replay: " << error.what() << '\n';
    return 1;
  }
}
