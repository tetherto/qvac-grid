#pragma once

#include "qvac_grid/model_executor/constrained_decoding.h"

#include <functional>
#include <future>
#include <atomic>
#include <map>
#include <optional>
#include <string>

namespace qvac_grid {

using GrammarKey = std::pair<std::string, std::string>;
struct InvalidGrammarObject {
  std::string error_message;
};
struct GrammarValue {
  // An unadvanced template. Each request receives copy(), never this matcher.
  std::shared_ptr<const TokenConstraint> grammar;
  std::optional<InvalidGrammarObject> invalid;
};

// Scheduler-owned cache and a background executor. Cache insertion happens when
// GrammarManager consumes a future, so simultaneous misses remain independent.
class BaseGrammarBackend {
public:
  using Compile = std::function<std::unique_ptr<TokenConstraint>(const GrammarKey&)>;
  struct Future {
    std::shared_future<GrammarValue> value;
    // pending=0, running=1, cancelled=2. cancel() prevents queued work from
    // starting and leaves running work alone.
    std::shared_ptr<std::atomic<int>> state;
    bool ready() const {
      return value.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }
    GrammarValue get() const { return value.get(); }
    void cancel() const {
      int pending = 0;
      state->compare_exchange_strong(pending, 2);
    }
  };
  struct Lookup {
    GrammarValue value;
    Future future;
    bool cache_hit = false;
  };
  explicit BaseGrammarBackend(Compile compile);
  virtual ~BaseGrammarBackend();
  BaseGrammarBackend(const BaseGrammarBackend&) = delete;
  BaseGrammarBackend& operator=(const BaseGrammarBackend&) = delete;
  [[nodiscard]] Lookup get_cached_or_future_value(const GrammarKey& key);
  void set_cache(const GrammarKey& key, GrammarValue value);
  void reset();

private:
  class Executor;
  std::map<GrammarKey, GrammarValue> cache_;
  std::unique_ptr<Executor> executor_;
};

[[nodiscard]] std::unique_ptr<BaseGrammarBackend> create_grammar_backend(
    std::string_view name, const std::filesystem::path& model_directory,
    std::vector<std::int64_t> stop_token_ids, std::int64_t vocabulary_size);

} // namespace qvac_grid
