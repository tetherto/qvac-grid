#include "qvac_grid/constrained/xgrammar_backend.h"

namespace qvac_grid {
namespace {
BaseGrammarBackend::Compile make_compile(const std::filesystem::path& model_directory,
    std::vector<std::int64_t> stop_token_ids, std::int64_t vocabulary_size) {
  // The task owns its compiler independently of the backend's destruction:
  // BaseGrammarBackend joins workers before releasing their captured owner.
  auto compiler = std::make_shared<ConstraintCompiler>(
      model_directory, std::move(stop_token_ids), vocabulary_size);
  return [compiler](const GrammarKey& key) {
    const auto& [kind, payload] = key;
    return compiler->compile(kind == "json" ? "json_schema" :
                             kind == "ebnf" || kind == "full_assistant_ebnf" ? "grammar" : kind,
                             payload);
  };
}
} // namespace
XGrammarGrammarBackend::XGrammarGrammarBackend(
    const std::filesystem::path& model_directory,
    std::vector<std::int64_t> stop_token_ids, std::int64_t vocabulary_size)
    : BaseGrammarBackend(make_compile(model_directory, std::move(stop_token_ids), vocabulary_size)) {}
} // namespace qvac_grid
