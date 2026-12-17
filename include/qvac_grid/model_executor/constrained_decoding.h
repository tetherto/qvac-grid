#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>
#include <stdexcept>
#include <vector>
#include <span>

namespace qvac_grid {

class PackageKernels;

class TokenConstraint {
public:
  virtual ~TokenConstraint() = default;
  // A fresh matcher over the same compiled grammar.
  [[nodiscard]] virtual std::unique_ptr<TokenConstraint> copy() const {
    throw std::logic_error("grammar backend does not implement copy()");
  }
  virtual void accept(std::uint32_t token_id) = 0;
  [[nodiscard]] virtual bool completed() const = 0;
  // XGrammar may accept an empty suffix before EOS; only a consumed stop
  // token terminates the matcher and the request.
  [[nodiscard]] virtual bool terminated() const = 0;
  // Speculative decoding walks draft branches, fills a mask at each accepted
  // node, and rolls the matcher back before committing the winner.
  virtual void fill_bitmask_cpu(at::Tensor &row) = 0;
  [[nodiscard]] virtual bool accept_speculative(std::uint32_t token_id) = 0;
  virtual void rollback_speculative(std::uint32_t token_count) = 0;
};

// Resolved CPU GrammarTree snapshots: root is already committed, draft children
// are temporarily accepted to construct per-verify-row masks, then rolled back.
void apply_speculative_tree_grammar(at::Tensor& logits, const at::Tensor& candidates,
    const at::Tensor& next_token, const at::Tensor& next_sibling,
    std::span<TokenConstraint *const> grammars, const PackageKernels& kernels);

// candidates is the resolved CPU GrammarTree snapshot staged before verify.
// Build after the previous-result grammar barrier; apply after logit adjustments.
// Undefined for an unconstrained batch. The returned mask owns device storage.
at::Tensor build_speculative_chain_grammar_mask(const at::Tensor& candidates,
    std::span<TokenConstraint *const> grammars, std::int64_t vocab_size,
    const at::Device& device);
void apply_speculative_chain_grammar(at::Tensor &logits,
                                     const at::Tensor &candidates,
                                     std::span<TokenConstraint *const> grammars,
                                     const PackageKernels& kernels);

// While the request is still reasoning, no mask is applied and the wrapper
// only watches for the think-end token sequence; once it is complete the
// inner grammar takes over. Speculative accept/rollback keep both the matcher
// history and the inner grammar in step.
[[nodiscard]] std::unique_ptr<TokenConstraint> wrap_reasoning_constraint(
    std::unique_ptr<TokenConstraint> grammar,
    std::vector<std::int32_t> think_end_ids, bool reasoning);

class ConstraintCompiler final {
public:
  // vocabulary_size is the model's (config vocab_size), the width of the
  // logits the token bitmask covers.
  ConstraintCompiler(const std::filesystem::path &model_directory,
                     std::vector<std::int64_t> stop_token_ids,
                     std::int64_t vocabulary_size);
  ~ConstraintCompiler();
  ConstraintCompiler(const ConstraintCompiler &) = delete;
  ConstraintCompiler &operator=(const ConstraintCompiler &) = delete;

  [[nodiscard]] std::unique_ptr<TokenConstraint>
  compile(std::string_view kind, std::string_view payload) const;
  // Tokenizes a marker with the same tokenizer the grammar matcher uses,
  // without special tokens.
  [[nodiscard]] std::vector<std::int32_t> encode(std::string_view text) const;
  [[nodiscard]] static bool available() noexcept;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace qvac_grid
