#include "qvac_grid/speculative/external_corpus_manager.h"
#include "qvac_grid/entrypoints/http_json.h"

#include <chrono>
#include <condition_variable>
#include <iostream>
#include <iterator>
#include <mutex>
#include <stdexcept>

using namespace qvac_grid;
using json::Value;
namespace {
Value output(const AddExternalCorpusReqOutput& r) {
  return Value(Value::Object{{"success", Value(r.success)}, {"corpus_id", Value(r.corpus_id)},
      {"message", Value(r.message)}, {"loaded_token_count", Value(static_cast<std::int64_t>(r.loaded_token_count))},
      {"request_id", Value(r.request_id)}});
}
Value counts(const std::map<std::string, std::int64_t>& values) {
  Value::Object result;
  for (const auto& [id, count] : values) result.emplace(id, Value(count));
  return Value(std::move(result));
}
template<class T> Value array(const std::vector<T>& values) {
  Value::Array result;
  for (auto value : values) result.emplace_back(static_cast<std::int64_t>(value));
  return Value(std::move(result));
}
NgramTokens tokens(const Value& row) {
  NgramTokens result;
  for (const auto& token : row.array()) result.push_back(static_cast<std::int32_t>(token.integer()));
  return result;
}
}  // namespace
int main() {
  try {
    const std::string input{std::istreambuf_iterator<char>(std::cin), {}};
    const auto scenario = json::parse(input);
    NgramCorpusOptions options;
    options.capacity = 4096;
    options.max_trie_depth = 8;
    options.draft_token_num = 4;
    options.external_corpus_max_tokens = scenario.at("budget").integer();
    options.match_type = scenario.at("mode").string();
    NgramCorpus corpus(options);
    std::mutex mutex;
    std::condition_variable cv;
    bool released = false, finished = false;
    std::string fault;
    Value::Array replies, events;
    const auto scheduler_thread = std::this_thread::get_id();
    const auto assert_scheduler = [&] {
      if (std::this_thread::get_id() != scheduler_thread)
        throw std::runtime_error("bookkeeping or response ran outside scheduler thread");
    };
    ExternalCorpusManager manager({
        [&](const std::string& id, const std::vector<NgramTokens>& chunks) {
          if (std::this_thread::get_id() == scheduler_thread)
            throw std::runtime_error("load ran on scheduler thread");
          std::unique_lock lock(mutex);
          cv.wait(lock, [&] { return released; });
          lock.unlock();
          struct Signal {
            std::mutex& mutex; std::condition_variable& cv; bool& finished;
            ~Signal() { { std::lock_guard lock(mutex); finished = true; } cv.notify_one(); }
          } signal{mutex, cv, finished};
          if (fault == "load") throw std::runtime_error("injected load failure");
          std::size_t index = 0;
          return corpus.load_external_corpus_named(id, [&]() -> std::optional<NgramTokens> {
            if (fault == "chunk" && index == 1) throw std::runtime_error("injected chunk failure");
            if (index == chunks.size()) return std::nullopt;
            return chunks[index++];
          });
        },
        [&](const std::string& id, std::size_t count) {
          assert_scheduler();
          events.emplace_back("commit:" + id);
          corpus.commit_external_corpus_load(id, count);
        },
        [&](const std::string& id) {
          assert_scheduler();
          if (id == "remove-error") throw std::runtime_error("injected remove failure");
          corpus.remove_external_corpus(id);
        },
        [&] {
          assert_scheduler();
          if (fault == "list") throw std::runtime_error("injected list failure");
          return corpus.list_external_corpora();
        }}, [&](AddExternalCorpusReqOutput result, const AddExternalCorpusReqInput& req) {
          assert_scheduler();
          if (req.request_id != result.request_id || req.token_chunks == std::nullopt)
            throw std::runtime_error("deferred response lost original request");
          events.emplace_back("send:" + req.request_id);
          replies.push_back(output(result));
        });
    const auto release = [&] {
      { std::lock_guard lock(mutex); released = true; }
      cv.notify_one();
    };
    const auto finish = [&] {
      release();
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
      while (manager.has_pending_load()) {
        manager.check_pending_load();
        if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("loader timeout");
        std::this_thread::yield();
      }
    };
    Value::Array results;
    try {
      std::size_t request_index = 0;
      for (const auto& op : scenario.at("operations").array()) {
        Value value;
        const auto& kind = op.at("op").string();
        if (kind == "add") {
          if (!manager.has_pending_load()) {
            { std::lock_guard lock(mutex); released = finished = false; }
            fault = op.object().contains("fault") ? op.at("fault").string() : "";
          }
          AddExternalCorpusReqInput req;
          req.request_id = "request-" + std::to_string(request_index++);
          req.corpus_id = op.at("id").string();
          req.token_chunks.emplace();
          for (const auto& chunk : op.at("chunks").array()) req.token_chunks->push_back(tokens(chunk));
          if (auto response = manager.add(std::move(req))) value = output(*response);
        } else if (kind == "poll") {
          manager.check_pending_load();
        } else if (kind == "finish") {
          finish();
        } else if (kind == "finish_without_poll") {
          release();
          std::unique_lock lock(mutex);
          if (!cv.wait_for(lock, std::chrono::seconds(10), [&] { return finished; }))
            throw std::runtime_error("worker timeout");
        } else if (kind == "list") {
          const auto result = manager.list({"list"});
          value = Value(Value::Object{{"success", Value(result.success)},
              {"message", Value(result.message)}, {"corpus_token_counts", counts(result.corpus_token_counts)}});
        } else if (kind == "remove") {
          const auto result = manager.remove({op.at("id").string(), "remove"});
          value = Value(Value::Object{{"success", Value(result.success)}, {"message", Value(result.message)}});
        } else if (kind == "budget") {
          value = Value(static_cast<std::int64_t>(corpus.remaining_token_budget()));
        } else if (kind == "reset") {
          corpus.synchronize(); corpus.reset();
        } else if (kind == "get") {
          const auto tail = tokens(op.at("tail"));
          const std::vector<std::string> ids{"query"};
          const std::vector<std::size_t> lengths{tail.size()};
          auto found = corpus.batch_get(ids, {tail}, lengths);
          value = Value(Value::Object{{"tokens", array(found.tokens)}, {"mask", array(found.mask)}});
        } else throw std::runtime_error("unknown operation: " + kind);
        results.emplace_back(Value::Object{{"value", std::move(value)}, {"pending", Value(manager.has_pending_load())},
            {"replies", Value(replies)}, {"events", Value(events)}});
      }
      if (manager.has_pending_load()) finish();
    } catch (...) {
      // Never leave a blocked fixture thread behind, including on test errors.
      release();
      throw;
    }
    corpus.synchronize();
    std::cout << http_json::serialize_json(Value(std::move(results))) << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
