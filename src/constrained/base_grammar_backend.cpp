#include "qvac_grid/constrained/base_grammar_backend.h"
#include "qvac_grid/constrained/grammar_backend_name.h"
#include "qvac_grid/constrained/xgrammar_backend.h"
#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace qvac_grid {
namespace {
bool contains_nul(const json::Value& value) {
  if (value.is_string()) return value.string().find('\0') != std::string::npos;
  if (value.is_array()) {
    for (const auto& item : value.array()) if (contains_nul(item)) return true;
  } else if (value.is_object()) {
    for (const auto& [key, item] : value.object())
      if (key.find('\0') != std::string::npos || contains_nul(item)) return true;
  }
  return false;
}
bool grammar_key_contains_nul(const GrammarKey& key) {
  if (key.second.find('\0') != std::string::npos) return true;
  if (key.first != "json" && key.first != "structural_tag") return false;
  try { return contains_nul(json::parse(key.second)); }
  catch (const std::exception&) { return false; } // backend reports malformed JSON
}
} // namespace

class BaseGrammarBackend::Executor {
public:
  explicit Executor(Compile compile) : compile_(std::move(compile)) {}
  ~Executor() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    available_.notify_all();
    for (auto& worker : workers_) worker.join();
  }

  Future submit(const GrammarKey& key) {
    auto state = std::make_shared<std::atomic<int>>(0);
    auto task = std::make_shared<std::packaged_task<GrammarValue()>>(
        [compile = compile_, key, state] {
          int pending = 0;
          if (!state->compare_exchange_strong(pending, 1))
            return GrammarValue{{}, InvalidGrammarObject{"Grammar compilation cancelled"}};
          try {
            if (grammar_key_contains_nul(key))
              return GrammarValue{{}, InvalidGrammarObject{
                  "Invalid " + key.first + ": NUL bytes (\\u0000) are not allowed"}};
            auto grammar = compile(key);
            if (!grammar) return GrammarValue{{}, InvalidGrammarObject{"Unknown grammar error"}};
            return GrammarValue{std::move(grammar), {}};
          } catch (const std::exception& error) {
            // A compile error becomes an InvalidGrammarObject.
            return GrammarValue{{}, InvalidGrammarObject{error.what()}};
          }
        });
    auto future = task->get_future().share();
    {
      std::lock_guard lock(mutex_);
      tasks_.push_back(std::move(task));
      // ThreadPoolExecutor's default bound; threads start only on misses.
      const auto maximum = std::min(32u, std::thread::hardware_concurrency() + 4);
      if (tasks_.size() > idle_ && workers_.size() < maximum)
        workers_.emplace_back([this] { run(); });
    }
    available_.notify_one();
    return {std::move(future), std::move(state)};
  }

private:
  void run() {
    for (;;) {
      std::shared_ptr<std::packaged_task<GrammarValue()>> task;
      {
        std::unique_lock lock(mutex_);
        ++idle_;
        available_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
        --idle_;
        if (stopping_) return; // discard tasks that have not started
        task = std::move(tasks_.front());
        tasks_.pop_front();
      }
      (*task)();
    }
  }
  Compile compile_;
  std::mutex mutex_;
  std::condition_variable available_;
  bool stopping_ = false;
  std::size_t idle_ = 0;
  std::deque<std::shared_ptr<std::packaged_task<GrammarValue()>>> tasks_;
  std::vector<std::thread> workers_;
};

BaseGrammarBackend::BaseGrammarBackend(Compile compile)
    : executor_(std::make_unique<Executor>(std::move(compile))) {}
BaseGrammarBackend::~BaseGrammarBackend() = default;
BaseGrammarBackend::Lookup BaseGrammarBackend::get_cached_or_future_value(const GrammarKey& key) {
  if (const auto it = cache_.find(key); it != cache_.end())
    return {it->second, {}, true};
  return {{}, executor_->submit(key), false};
}
void BaseGrammarBackend::set_cache(const GrammarKey& key, GrammarValue value) {
  cache_[key] = std::move(value);
}
void BaseGrammarBackend::reset() { cache_.clear(); }

std::unique_ptr<BaseGrammarBackend> create_grammar_backend(
    std::string_view name, const std::filesystem::path& model_directory,
    std::vector<std::int64_t> stop_token_ids, std::int64_t vocabulary_size) {
  validate_grammar_backend(name);
  return std::make_unique<XGrammarGrammarBackend>(
      model_directory, std::move(stop_token_ids), vocabulary_size);
}

} // namespace qvac_grid
