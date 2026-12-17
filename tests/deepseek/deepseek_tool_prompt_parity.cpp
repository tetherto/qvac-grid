// DeepSeek V4 tokenizer parity: the checkpoint's tokenizer.json pre-split
// (DeepSeek's numeric, CJK and byte-level split sequence, not the Qwen
// regex) and encode_prompt's plain-region encoding, which ignores
// added-token spellings. Prompt rendering itself is checked by
// qvac_grid_deepseek_chat_recipe_parity.
#include "qvac_grid/models/deepseek_v4/deepseek_recipe.h"
#include "qvac_grid/tokenization/tokenizer.h"

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2)
    throw std::invalid_argument("usage: qvac_grid_deepseek_tool_prompt_parity MODEL");
  qvac_grid::Tokenizer tokenizer{std::filesystem::path(argv[1])};
  std::cout << "vocab_size=" << tokenizer.vocabulary_size()
            << " dsml_token=" << tokenizer.encoded_vocabulary().at(128825)
            << std::endl;

  // These IDs come from the checkpoint's Hugging Face tokenizer.
  const struct {
    std::string text;
    std::vector<std::uint32_t> ids;
  } tokenizer_cases[] = {
      {"RFC 2119", {122729, 223, 12321, 27}},
      {"  1", {262, 19}},
      {"日本abc", {6392, 32372}},
      {"dont redo", {70, 1039, 322, 4016}},
      {"Café", {37, 15702, 17793}},
      {"A\n  1", {35, 201, 262, 19}},
  };
  for (const auto &test : tokenizer_cases) {
    if (tokenizer.encode(test.text) != test.ids)
      throw std::runtime_error("DeepSeek tokenizer pre-split differs from upstream");
    if (tokenizer.encode_plain(test.text) != test.ids)
      throw std::runtime_error("DeepSeek plain encoding differs on text without added tokens");
  }

  // An added-token spelling is one id in text the tokenizer splits, and plain
  // text in a prompt's plain region; an explicit special range is its id.
  const auto user = tokenizer.added_token_id("<｜User｜>");
  if (!user || tokenizer.encode("<｜User｜>") != std::vector<std::uint32_t>{*user} ||
      tokenizer.encode_plain("<｜User｜>").size() < 2 || !tokenizer.is_added_token(*user))
    throw std::runtime_error("DeepSeek added-token handling differs from the recipe tokenizer");
  qvac_grid::deepseek_recipe::Prompt prompt;
  prompt.push_plain("a<｜User｜>");
  prompt.push_special("<｜User｜>");
  std::vector<std::uint32_t> expected = tokenizer.encode_plain("a<｜User｜>");
  expected.push_back(*user);
  if (qvac_grid::deepseek_recipe::encode_prompt(tokenizer, prompt) != expected)
    throw std::runtime_error("DeepSeek prompt special ranges encode wrongly");
}
