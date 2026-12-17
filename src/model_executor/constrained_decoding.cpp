#include "qvac_grid/model_executor/constrained_decoding.h"
#include "qvac_grid/kernels/grammar_ops.h"
#include "qvac_grid/sampling/grammar_accept.h"

#include "qvac_grid/tokenization/tokenizer.h"

#include <limits>
#include <functional>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef QVAC_GRID_ENABLE_XGRAMMAR
#include <dlpack/dlpack.h>
#include <xgrammar/xgrammar.h>
#endif

namespace qvac_grid {

namespace {

// KMP-style advance over the think-end token sequence.
class TokenSequenceMatcher final {
public:
  explicit TokenSequenceMatcher(std::vector<std::int32_t> sequence)
      : sequence_(std::move(sequence)) {
    if (sequence_.empty())
      throw std::invalid_argument("reasoning terminator must not be empty");
  }

  [[nodiscard]] std::size_t size() const noexcept { return sequence_.size(); }

  // Returns the match length after consuming `token` with `matched` tokens
  // already matched (the longest suffix of matched+token that is a prefix).
  [[nodiscard]] std::size_t advance(std::size_t matched,
                                    std::int32_t token) const {
    if (matched < sequence_.size() && sequence_[matched] == token)
      return matched + 1;
    std::vector<std::int32_t> window(sequence_.begin(),
                                     sequence_.begin() + matched);
    window.push_back(token);
    for (std::size_t length = std::min(window.size(), sequence_.size());
         length > 0; --length) {
      bool prefix = true;
      for (std::size_t index = 0; index < length && prefix; ++index)
        prefix = window[window.size() - length + index] == sequence_[index];
      if (prefix && length < sequence_.size()) return length;
      if (prefix && length == sequence_.size()) return length;
    }
    return 0;
  }

private:
  std::vector<std::int32_t> sequence_;
};

// Reasoning grammar wrapper in its default configuration: no strict-thinking
// token filter and no max_think_tokens, so thinking is unconstrained.
class ReasonerTokenConstraint final : public TokenConstraint {
public:
  ReasonerTokenConstraint(std::unique_ptr<TokenConstraint> grammar,
                          std::vector<std::int32_t> think_end_ids,
                          bool reasoning)
      : grammar_(std::move(grammar)), matcher_(std::move(think_end_ids)) {
    if (reasoning) {
      tokens_in_think_ = 0;
      tokens_after_end_ = -1;
    } else {
      tokens_in_think_ = -1;
      tokens_after_end_ = 0;
    }
  }

  void accept(std::uint32_t token_id) override {
    if (is_generation() && grammar_) grammar_->accept(token_id);
    transfer_state(static_cast<std::int32_t>(token_id));
  }

  [[nodiscard]] bool completed() const override {
    return is_generation() && grammar_ ? grammar_->completed() : false;
  }

  [[nodiscard]] bool terminated() const override {
    return is_generation() && grammar_ ? grammar_->terminated() : false;
  }

  void fill_bitmask_cpu(at::Tensor &row) override {
    if (is_generation() && grammar_) {
      grammar_->fill_bitmask_cpu(row);
      return;
    }
    // Thinking (or no inner grammar): every token stays allowed.
    row.fill_(-1);
  }

  [[nodiscard]] bool accept_speculative(std::uint32_t token_id) override {
    if (is_generation() && grammar_ &&
        !grammar_->accept_speculative(token_id))
      return false;
    transfer_state(static_cast<std::int32_t>(token_id));
    return true;
  }

  void rollback_speculative(std::uint32_t token_count) override {
    if (grammar_) {
      const std::int64_t steps_after = std::min<std::int64_t>(
          token_count, std::max<std::int64_t>(0, tokens_after_end_));
      if (steps_after > 0)
        grammar_->rollback_speculative(
            static_cast<std::uint32_t>(steps_after));
    }
    for (std::uint32_t step = 0; step < token_count; ++step) rollback_state();
  }

private:
  [[nodiscard]] bool is_thinking() const noexcept {
    return tokens_in_think_ >= 0 && tokens_after_end_ == -1;
  }
  [[nodiscard]] bool is_generation() const noexcept {
    return tokens_after_end_ >= 0;
  }

  void transfer_state(std::int32_t token) {
    if (is_thinking()) {
      const std::size_t previous_match = matched_think_end_;
      match_history_.push_back(previous_match);
      const std::size_t matched = matcher_.advance(previous_match, token);
      if (matched == matcher_.size()) {
        matched_think_end_ = 0;
        tokens_after_end_ = 0;
      } else {
        tokens_in_think_ += static_cast<std::int64_t>(previous_match) + 1 -
                            static_cast<std::int64_t>(matched);
        matched_think_end_ = matched;
      }
    } else if (is_generation()) {
      ++tokens_after_end_;
    }
  }

  void rollback_state() {
    if (is_thinking()) {
      if (!match_history_.empty()) {
        const std::size_t previous_match = match_history_.back();
        match_history_.pop_back();
        tokens_in_think_ -= static_cast<std::int64_t>(previous_match) + 1 -
                            static_cast<std::int64_t>(matched_think_end_);
        matched_think_end_ = previous_match;
      }
    } else if (is_generation()) {
      if (tokens_after_end_ == 0) {
        if (!match_history_.empty()) {
          tokens_after_end_ = -1;
          matched_think_end_ = match_history_.back();
          match_history_.pop_back();
        }
      } else if (tokens_after_end_ > 0) {
        --tokens_after_end_;
      }
    }
  }

  std::unique_ptr<TokenConstraint> grammar_;
  TokenSequenceMatcher matcher_;
  std::int64_t tokens_in_think_ = -1;
  std::int64_t tokens_after_end_ = -1;
  std::size_t matched_think_end_ = 0;
  std::vector<std::size_t> match_history_;
};

} // namespace

void apply_speculative_tree_grammar(at::Tensor& logits, const at::Tensor& candidates,
    const at::Tensor& next_token, const at::Tensor& next_sibling,
    std::span<TokenConstraint *const> grammars, const PackageKernels& kernels) {
  if (std::none_of(grammars.begin(), grammars.end(), [](auto* g) { return g != nullptr; })) return;
  const auto batch = candidates.size(0), width = candidates.size(1), vocab = logits.size(1);
  if (!candidates.is_cpu() || !next_token.is_cpu() || !next_sibling.is_cpu() ||
      candidates.scalar_type() != at::kLong || next_token.scalar_type() != at::kLong ||
      next_sibling.scalar_type() != at::kLong || !candidates.is_contiguous() ||
      !next_token.is_contiguous() || !next_sibling.is_contiguous() ||
      static_cast<std::int64_t>(grammars.size()) != batch || logits.size(0) != batch * width ||
      next_token.sizes() != candidates.sizes() || next_sibling.sizes() != candidates.sizes())
    throw std::invalid_argument("grammar tree does not match verify logits");
  const auto* tokens = candidates.const_data_ptr<std::int64_t>();
  const auto* children = next_token.const_data_ptr<std::int64_t>();
  const auto* siblings = next_sibling.const_data_ptr<std::int64_t>();
  auto mask = allocate_token_bitmask(vocab, batch * width, logits.device());
  for (std::int64_t row = 0; row < batch; ++row) {
    auto* grammar = grammars[row];
    if (!grammar || grammar->terminated()) continue;
    const auto offset = row * width;
    std::uint32_t walked = 0;
    std::function<void(std::int64_t, std::int64_t)> visit = [&](std::int64_t node, std::int64_t parent) {
      bool allowed = true;
      if (node != 0) {
        const auto token = tokens[offset + node];
        const auto* words = mask[offset + parent].const_data_ptr<std::int32_t>();
        allowed = token >= 0 && token < vocab &&
            (static_cast<std::uint32_t>(words[token / 32]) & (1U << (token % 32)));
      }
      if (allowed) {
        if (node != 0) {
          if (!grammar->accept_speculative(static_cast<std::uint32_t>(tokens[offset + node]))) {
            // Stale mask/matcher disagreement prunes this branch; failed
            // acceptance has not advanced the matcher.
            const auto token = tokens[offset + node];
            mask[offset + parent].data_ptr<std::int32_t>()[token / 32] &=
                ~static_cast<std::int32_t>(1U << (token % 32));
            allowed = false;
          } else ++walked;
        }
        if (allowed && !grammar->terminated()) {
          auto values = mask[offset + node];
          grammar->fill_bitmask_cpu(values);
          if (children[offset + node] != -1) visit(children[offset + node], node);
        }
        if (allowed && node != 0) { grammar->rollback_speculative(1); --walked; }
      }
      if (siblings[offset + node] != -1) visit(siblings[offset + node], parent);
    };
    try { visit(0, -1); }
    catch (...) { grammar->rollback_speculative(walked); throw; }
  }
  apply_token_bitmask_inplace(logits, mask.to(logits.device(), true), kernels);
}

at::Tensor build_speculative_chain_grammar_mask(const at::Tensor& candidates,
    std::span<TokenConstraint *const> grammars, std::int64_t vocab,
    const at::Device& device) {
  if (std::none_of(grammars.begin(), grammars.end(), [](auto *g) { return g != nullptr; }))
    return {};
  const auto batch = candidates.size(0), width = candidates.size(1);
  if (!candidates.is_cpu() || candidates.scalar_type() != at::kLong ||
      !candidates.is_contiguous() ||
      static_cast<std::int64_t>(grammars.size()) != batch)
    throw std::invalid_argument("grammar chain does not match verify logits");
  const auto *tokens = candidates.const_data_ptr<std::int64_t>();
  at::Tensor mask = allocate_token_bitmask(vocab, batch * width, device);
  for (std::int64_t row = 0; row < batch; ++row) {
    auto *grammar = grammars[row];
    if (!grammar || grammar->terminated()) continue;
    std::uint32_t walked = 0;
    try {
      for (std::int64_t node = 0; node < width; ++node) {
        if (node != 0) {
          const auto token = tokens[row * width + node];
          const auto *words = mask[row * width + node - 1].const_data_ptr<std::int32_t>();
          if (token < 0 || token >= vocab ||
              !(static_cast<std::uint32_t>(words[token / 32]) & (1U << (token % 32))))
            break;
          if (!grammar->accept_speculative(static_cast<std::uint32_t>(token))) {
            mask[row * width + node - 1].data_ptr<std::int32_t>()[token / 32] &=
                ~static_cast<std::int32_t>(1U << (token % 32));
            break;
          }
          ++walked;
        }
        if (grammar->terminated()) break;
        at::Tensor values = mask[row * width + node];
        grammar->fill_bitmask_cpu(values);
      }
    } catch (...) {
      grammar->rollback_speculative(walked);
      throw;
    }
    grammar->rollback_speculative(walked);
  }
  return mask.to(device, true);
}

void apply_speculative_chain_grammar(at::Tensor& logits, const at::Tensor& candidates,
    std::span<TokenConstraint *const> grammars, const PackageKernels& kernels) {
  if (std::none_of(grammars.begin(), grammars.end(), [](auto* g) { return g != nullptr; })) return;
  if (logits.size(0) != candidates.size(0) * candidates.size(1))
    throw std::invalid_argument("grammar chain does not match verify logits");
  auto mask = build_speculative_chain_grammar_mask(candidates, grammars,
      logits.size(1), logits.device());
  apply_token_bitmask_inplace(logits, mask, kernels);
}

std::unique_ptr<TokenConstraint> wrap_reasoning_constraint(
    std::unique_ptr<TokenConstraint> grammar,
    std::vector<std::int32_t> think_end_ids, bool reasoning) {
  return std::make_unique<ReasonerTokenConstraint>(
      std::move(grammar), std::move(think_end_ids), reasoning);
}

#ifdef QVAC_GRID_ENABLE_XGRAMMAR
namespace {

class XGrammarConstraint final : public TokenConstraint {
public:
  XGrammarConstraint(xgrammar::CompiledGrammar grammar,
                     std::vector<int> stop_token_ids, std::string key_string)
      : grammar_(grammar), stop_token_ids_(std::move(stop_token_ids)),
        matcher_(grammar_, stop_token_ids_),
        vocabulary_size_(grammar.GetTokenizerInfo().GetVocabSize()),
        key_string_(std::move(key_string)) {}

  std::unique_ptr<TokenConstraint> copy() const override {
    return std::make_unique<XGrammarConstraint>(grammar_, stop_token_ids_, key_string_);
  }

  void accept(std::uint32_t token_id) override {
    if (matcher_.IsTerminated()) return;
    if (!matcher_.AcceptToken(static_cast<std::int32_t>(token_id)))
      throw GrammarAcceptError(
          grammar_rejected_token_message(token_id, accepted_tokens_, key_string_));
    accepted_tokens_.push_back(token_id);
  }

  [[nodiscard]] bool completed() const override {
    return matcher_.IsCompleted();
  }

  [[nodiscard]] bool terminated() const override {
    return matcher_.IsTerminated();
  }

  void fill_bitmask_cpu(at::Tensor &row) override {
    if (!row.device().is_cpu() || row.scalar_type() != at::kInt ||
        !row.is_contiguous() || row.numel() != (vocabulary_size_ + 31) / 32)
      throw std::invalid_argument("invalid speculative grammar bitmask row");
    if (matcher_.IsTerminated()) {
      row.fill_(-1);
      return;
    }
    DLTensor mask{};
    mask.data = row.data_ptr();
    mask.device = {kDLCPU, 0};
    mask.ndim = 1;
    mask.dtype = {static_cast<std::uint8_t>(kDLInt), 32, 1};
    std::int64_t shape = row.numel();
    mask.shape = &shape;
    if (!matcher_.FillNextTokenBitmask(&mask)) row.fill_(-1);
  }

  [[nodiscard]] bool accept_speculative(std::uint32_t token_id) override {
    const bool accepted = matcher_.AcceptToken(static_cast<std::int32_t>(token_id));
    if (accepted) accepted_tokens_.push_back(token_id);
    return accepted;
  }

  void rollback_speculative(std::uint32_t token_count) override {
    if (token_count > 0) {
      matcher_.Rollback(static_cast<int>(token_count));
      accepted_tokens_.resize(accepted_tokens_.size() - token_count);
    }
  }

private:
  xgrammar::CompiledGrammar grammar_;
  std::vector<int> stop_token_ids_;
  xgrammar::GrammarMatcher matcher_;
  std::int64_t vocabulary_size_ = 0;
  std::string key_string_;
  std::vector<std::uint32_t> accepted_tokens_;
};

} // namespace

class ConstraintCompiler::Impl final {
public:
  Impl(const std::filesystem::path &model_directory,
       std::vector<std::int64_t> stop_token_ids,
       std::int64_t vocabulary_size)
      : tokenizer_(std::make_unique<Tokenizer>(model_directory)) {
    const Tokenizer &tokenizer = *tokenizer_;
    if (vocabulary_size <= 0)
      throw std::invalid_argument(
          "constrained decoding needs the model's vocabulary size");
    std::vector<int32_t> stops;
    stops.reserve(stop_token_ids.size());
    for (const auto token : stop_token_ids)
      stops.push_back(static_cast<int32_t>(token));
    tokenizer_info_ = std::make_unique<xgrammar::TokenizerInfo>(
        tokenizer.encoded_vocabulary(), xgrammar::VocabType::BYTE_LEVEL,
        static_cast<int>(vocabulary_size), stops,
        /*add_prefix_space=*/false);
    compiler_ = std::make_unique<xgrammar::GrammarCompiler>(*tokenizer_info_);
    stop_token_ids_.assign(stops.begin(), stops.end());
  }

  std::unique_ptr<TokenConstraint> compile(std::string_view kind,
                                           std::string_view payload) const {
    xgrammar::CompiledGrammar grammar =
        kind == "json_schema"
            ? compiler_->CompileJSONSchema(std::string(payload))
            : kind == "regex"
                  ? compiler_->CompileRegex(std::string(payload))
                  : kind == "structural_tag"
                        ? compiler_->CompileStructuralTag(std::string(payload))
                  : compiler_->CompileGrammar(std::string(payload));
    return std::make_unique<XGrammarConstraint>(std::move(grammar),
                                                stop_token_ids_, std::string(payload));
  }

  [[nodiscard]] std::vector<std::int32_t> encode(std::string_view text) const {
    std::vector<std::int32_t> ids;
    for (const std::uint32_t id : tokenizer_->encode(text))
      ids.push_back(static_cast<std::int32_t>(id));
    return ids;
  }

private:
  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<xgrammar::TokenizerInfo> tokenizer_info_;
  std::unique_ptr<xgrammar::GrammarCompiler> compiler_;
  std::vector<int> stop_token_ids_;
};

#else

class ConstraintCompiler::Impl final {};

#endif

ConstraintCompiler::ConstraintCompiler(
    const std::filesystem::path &model_directory,
    std::vector<std::int64_t> stop_token_ids,
    std::int64_t vocabulary_size)
#ifdef QVAC_GRID_ENABLE_XGRAMMAR
    : impl_(std::make_unique<Impl>(model_directory,
                                   std::move(stop_token_ids),
                                   vocabulary_size)) {}
#else
    : impl_(std::make_unique<Impl>()) {
  (void)model_directory;
  (void)stop_token_ids;
  (void)vocabulary_size;
}
#endif

ConstraintCompiler::~ConstraintCompiler() = default;

std::unique_ptr<TokenConstraint>
ConstraintCompiler::compile(std::string_view kind,
                            std::string_view payload) const {
#ifdef QVAC_GRID_ENABLE_XGRAMMAR
  return impl_->compile(kind, payload);
#else
  (void)kind;
  (void)payload;
  throw std::runtime_error(
      "constrained decoding requires the packaged XGrammar C++ backend");
#endif
}

std::vector<std::int32_t>
ConstraintCompiler::encode(std::string_view text) const {
#ifdef QVAC_GRID_ENABLE_XGRAMMAR
  return impl_->encode(text);
#else
  (void)text;
  throw std::runtime_error(
      "constrained decoding requires the packaged XGrammar C++ backend");
#endif
}

bool ConstraintCompiler::available() noexcept {
#ifdef QVAC_GRID_ENABLE_XGRAMMAR
  return true;
#else
  return false;
#endif
}

} // namespace qvac_grid
