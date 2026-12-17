#include "qvac_grid/speculative/dflash_tokenizer.h"
#include "qvac_grid/tokenization/tokenizer.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <iostream>

using namespace qvac_grid;
using V = json::Value;
int main() {
  for (std::string line; std::getline(std::cin, line);) {
    const auto c = json::parse(line);
    std::unique_ptr<Tokenizer> tokenizer;
    if (!c.at("directory").is_null()) tokenizer = std::make_unique<Tokenizer>(c.at("directory").string());
    V::Object result;
    try {
      if (c.object().contains("register"))
        tokenizer->set_special_token("mask_token", c.at("register").string());
      const auto& override_id = c.at("override");
      result["id"] = V(resolve_dflash_mask_token_id(c.at("mask").string(),
          override_id.is_null() ? std::nullopt : std::optional(override_id.integer()),
          c.at("vocab").integer(), tokenizer.get()));
    } catch (const std::invalid_argument& error) {
      result["error"] = V(std::string(error.what())); result["type"] = V(std::string("ValueError"));
    } catch (const std::runtime_error& error) {
      result["error"] = V(std::string(error.what())); result["type"] = V(std::string("RuntimeError"));
    }
    if (tokenizer) {
      result["size"] = V(static_cast<std::int64_t>(tokenizer->vocabulary_size()));
      const auto mask = tokenizer->special_token("mask_token");
      result["mask"] = mask ? V(*mask) : V{};
      V::Array encoded, plain;
      const auto ids = tokenizer->encode(c.at("text").string());
      for (auto id : ids) encoded.emplace_back(static_cast<std::int64_t>(id));
      for (auto id : tokenizer->encode_plain("abc")) plain.emplace_back(static_cast<std::int64_t>(id));
      result["encoded"] = V(std::move(encoded));
      result["plain"] = V(std::move(plain));
      result["decoded"] = V(tokenizer->decode(ids));
      result["skip"] = V(tokenizer->decode(ids, true));
      result["backend"] = json::parse(tokenizer->backend_json());
    }
    std::cout << http_json::serialize_json(V(std::move(result))) << '\n';
  }
}
