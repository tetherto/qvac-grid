#include "qvac_grid/speculative/ngram_corpus.h"
#include "qvac_grid/entrypoints/http_json.h"

#include <iostream>
#include <iterator>
#include <stdexcept>

using qvac_grid::json::Value;
namespace {
template<class T> std::vector<T> numbers(const Value& value) {
  std::vector<T> result;
  for (const auto& item : value.array()) result.push_back(static_cast<T>(item.integer()));
  return result;
}
template<class T> Value array(const std::vector<T>& values) {
  Value::Array result;
  for (auto value : values) result.emplace_back(static_cast<std::int64_t>(value));
  return Value(std::move(result));
}
std::vector<std::string> strings(const Value& value) {
  std::vector<std::string> result;
  for (const auto& item : value.array()) result.push_back(item.string());
  return result;
}
std::vector<qvac_grid::NgramTokens> batches(const Value& value) {
  std::vector<qvac_grid::NgramTokens> result;
  for (const auto& row : value.array()) result.push_back(numbers<std::int32_t>(row));
  return result;
}
}  // namespace

int main() {
  try {
    std::string input{std::istreambuf_iterator<char>(std::cin), {}};
    const auto scenario = qvac_grid::json::parse(input);
    const auto& config = scenario.at("options").object();
    qvac_grid::NgramCorpusOptions options;
    auto size = [&](const char* name, std::size_t& target) {
      if (auto it = config.find(name); it != config.end())
        target = static_cast<std::size_t>(it->second.integer());
    };
    size("capacity", options.capacity);
    size("max_trie_depth", options.max_trie_depth);
    size("min_bfs_breadth", options.min_bfs_breadth);
    size("max_bfs_breadth", options.max_bfs_breadth);
    size("draft_token_num", options.draft_token_num);
    size("external_sam_budget", options.external_sam_budget);
    size("external_corpus_max_tokens", options.external_corpus_max_tokens);
    if (auto it = config.find("match_type"); it != config.end()) options.match_type = it->second.string();
    qvac_grid::NgramCorpus corpus(options);
    Value::Array results;
    for (const auto& op : scenario.at("operations").array()) {
      Value result;
      try {
        const auto& kind = op.at("op").string();
        if (kind == "put") corpus.batch_put(batches(op.at("tokens")));
        else if (kind == "sync") corpus.synchronize();
        else if (kind == "get") {
          const auto found = corpus.batch_get(strings(op.at("ids")), batches(op.at("tokens")),
                                               numbers<std::size_t>(op.at("lengths")));
          result = Value(Value::Object{{"tokens", array(found.tokens)}, {"mask", array(found.mask)}});
        } else if (kind == "erase") corpus.erase_match_state(strings(op.at("ids")));
        else if (kind == "reset") corpus.reset();
        else if (kind == "load") {
          auto chunks = batches(op.at("chunks"));
          std::size_t index = 0;
          auto loaded = corpus.load_external_corpus_named(op.at("id").string(), [&]()
              -> std::optional<qvac_grid::NgramTokens> {
            if (op.object().contains("fail_after") &&
                index == static_cast<std::size_t>(op.at("fail_after").integer()))
              throw std::runtime_error("injected chunk failure");
            if (index == chunks.size()) return std::nullopt;
            return std::move(chunks[index++]);
          });
          corpus.commit_external_corpus_load(op.at("id").string(), loaded);
          result = Value(static_cast<std::int64_t>(loaded));
        } else if (kind == "remove") corpus.remove_external_corpus(op.at("id").string());
        else if (kind == "list") {
          Value::Object entries;
          for (const auto& [id, count] : corpus.list_external_corpora()) entries.emplace(id, Value(count));
          result = Value(std::move(entries));
        } else if (kind == "remaining") result = Value(static_cast<std::int64_t>(corpus.remaining_token_budget()));
        else throw std::invalid_argument("unknown probe operation");
      } catch (const std::exception&) {
        result = Value(Value::Object{{"error", Value(true)}});
      }
      results.push_back(std::move(result));
    }
    corpus.synchronize();
    std::cout << qvac_grid::http_json::serialize_json(Value(std::move(results))) << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
