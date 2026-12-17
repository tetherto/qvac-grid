// One JSON request per line: {"directory": <dir with tokenizer.json>,
// "text": <string>}. Answers {"ids": [...], "seconds": <encode time>} or
// {"error": <message>}.
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/tokenization/tokenizer.h"
#include "qvac_grid/utils/json.h"

#include <chrono>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

using namespace qvac_grid;
using V = json::Value;

int main() {
  std::map<std::string, std::unique_ptr<Tokenizer>> tokenizers;
  for (std::string line; std::getline(std::cin, line);) {
    V::Object result;
    try {
      const auto request = json::parse(line);
      const auto& directory = request.at("directory").string();
      auto& tokenizer = tokenizers[directory];
      if (!tokenizer) tokenizer = std::make_unique<Tokenizer>(directory);
      const auto start = std::chrono::steady_clock::now();
      const auto ids = tokenizer->encode(request.at("text").string());
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      V::Array encoded;
      encoded.reserve(ids.size());
      for (const auto id : ids) encoded.emplace_back(static_cast<std::int64_t>(id));
      result["ids"] = V(std::move(encoded));
      result["seconds"] = V(seconds);
    } catch (const std::exception& error) {
      result["error"] = V(std::string(error.what()));
    }
    std::cout << http_json::serialize_json(V(std::move(result))) << '\n' << std::flush;
  }
}
