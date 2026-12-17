// Frozen startup prefixes from the pre-extraction HTTP frontend. Compare IDs,
// not decoded text: changing the prefix changes subsequent radix-cache reuse.
#include "qvac_grid/model_executor/serving_model_adapter.h"
#include "qvac_grid/entrypoints/server_args.h"

#include <iostream>
#include <sstream>

int main(int argc, char **argv) {
  try {
    if (argc != 4)
      throw std::invalid_argument("usage: server_warmup_smoke ARCHITECTURE MODEL GOLDENS");
    std::ifstream input(argv[3]);
    if (!input) throw std::runtime_error("cannot open warmup goldens");
    std::stringstream text;
    text << input.rdbuf();
    const auto goldens = qvac_grid::json::parse(text.str());
    const auto &expected = goldens.object().at("cases").object().at(argv[1])
                               .object().at("prompt_token_ids").array();
    qvac_grid::NativeTokenizerManager tokenizer(argv[2]);
    auto adapter = qvac_grid::make_serving_model_adapter(argv[1], argv[2]);
    const auto actual = adapter->process_warmup_request(argv[2], tokenizer);
    if (actual.size() != expected.size())
      throw std::runtime_error("startup prefix token count changed");
    for (std::size_t i = 0; i < actual.size(); ++i)
      if (actual[i] != expected[i].integer())
        throw std::runtime_error("startup prefix differs at token " + std::to_string(i));
    const auto text_request = adapter->process_server_warmup_request(argv[2], tokenizer, false);
    if (text_request.prompt_token_ids != actual || !text_request.image_data.empty())
      throw std::runtime_error("text warmup compatibility changed");
    if (!adapter->image_placeholder().empty()) {
      qvac_grid::ServerArgs speculative_args;
      speculative_args.model_path = argv[2];
      speculative_args.tp_size = 2;
      for (const auto* algorithm : {"NEXTN", "EAGLE"}) {
        speculative_args.speculative_algorithm = algorithm;
        const bool supported=adapter->image_speculative_mode(algorithm)==qvac_grid::ImageSpeculativeMode::PrefillOnly;
        if (bool(adapter->create_multimodal_processor(speculative_args)) != supported)
          throw std::runtime_error("image speculation processor must match adapter capability");
      }
      const auto image_request = adapter->process_server_warmup_request(argv[2], tokenizer, true);
      if (image_request.image_data.size() != 1 ||
          image_request.image_data.front().url != qvac_grid::kServerWarmupImage ||
          image_request.prompt_token_ids.empty() || image_request.prompt_token_ids.size() >= actual.size())
        throw std::runtime_error("image warmup must carry real media with unexpanded prompt IDs");
    }
    std::cout << argv[1] << ": " << actual.size() << " startup tokens exact\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
