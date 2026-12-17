#include "qvac_grid/speculative/ngram_worker.h"
#include "qvac_grid/entrypoints/http_json.h"

#include <iostream>
#include <iterator>

using qvac_grid::json::Value;
namespace {
template<class T> std::vector<T> numbers(const Value& value) {
  std::vector<T> result;
  for (const auto& item : value.array()) result.push_back(static_cast<T>(item.integer()));
  return result;
}
template<class T> Value array(const std::vector<T>& values) {
  Value::Array result;
  for (auto v : values) result.emplace_back(static_cast<std::int64_t>(v));
  return Value(std::move(result));
}
std::vector<qvac_grid::NgramTokens> batches(const Value& value) {
  std::vector<qvac_grid::NgramTokens> result;
  for (const auto& row : value.array()) result.push_back(numbers<std::int32_t>(row));
  return result;
}
Value arrays(const std::vector<qvac_grid::NgramTokens>& values) {
  Value::Array result;
  for (const auto& row : values) result.push_back(array(row));
  return Value(std::move(result));
}
}  // namespace

int main() {
  try {
    const std::string input{std::istreambuf_iterator<char>(std::cin), {}};
    const auto scenario = qvac_grid::json::parse(input);
    qvac_grid::NgramCorpusOptions options;
    const auto& config = scenario.at("options").object();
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
    qvac_grid::NgramDraftState worker(options);
    Value::Array results;
    for (const auto& op : scenario.at("operations").array()) {
      Value result;
      const auto& kind = op.at("op").string();
      if (kind == "prepare") {
        std::vector<std::vector<std::int64_t>> inputs, outputs;
        for (const auto& r : op.at("requests").array()) {
          inputs.push_back(numbers<std::int64_t>(r.at("input")));
          outputs.push_back(numbers<std::int64_t>(r.at("output")));
        }
        std::vector<qvac_grid::NgramRequestView> requests;
        std::size_t i = 0;
        for (const auto& r : op.at("requests").array()) {
          requests.push_back({r.at("id").string(), inputs[i], outputs[i],
              static_cast<std::size_t>(r.at("inflight").integer())});
          ++i;
        }
        const auto tokens = numbers<std::int32_t>(op.at("previous_tokens"));
        const auto lengths = numbers<std::size_t>(op.at("previous_lengths"));
        const auto draft = worker.prepare_draft_tokens(requests, {tokens, lengths});
        const auto links = qvac_grid::derive_ngram_tree_links(
            draft.tree.mask, requests.size(), options.draft_token_num);
        result = Value(Value::Object{{"tokens", array(draft.tree.tokens)},
            {"mask", array(draft.tree.mask)}, {"tails", arrays(draft.tails)},
            {"lengths", array(draft.total_lengths)}, {"next", array(links.next_token)},
            {"sibling", array(links.next_sibling)}});
      } else if (kind == "finish") worker.update_ngram_corpus();
      else if (kind == "put") worker.corpus().batch_put(batches(op.at("tokens")));
      else if (kind == "reset") worker.clear_cache_pool();
      else if (kind == "sync") worker.corpus().synchronize();
      else if (kind == "load") {
        auto chunks = batches(op.at("chunks"));
        std::size_t index = 0;
        const auto count = worker.corpus().load_external_corpus_named(op.at("id").string(),
            [&]() -> std::optional<qvac_grid::NgramTokens> {
              if (index == chunks.size()) return std::nullopt;
              return chunks[index++];
            });
        worker.corpus().commit_external_corpus_load(op.at("id").string(), count);
      } else throw std::runtime_error("unknown worker probe operation");
      results.push_back(std::move(result));
    }
    worker.corpus().synchronize();
    std::cout << qvac_grid::http_json::serialize_json(Value(std::move(results))) << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
