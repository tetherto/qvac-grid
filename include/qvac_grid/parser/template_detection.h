#pragma once

// Rule-based detection of a chat template's reasoning mode and of the
// --reasoning-parser / --tool-call-parser it implies, behind the `auto`
// value of both flags. Rules are checked in order and the first match wins;
// without a template the model architecture decides, then the tokenizer's
// response_template. Detection may name a parser QVAC Grid does not
// implement; the caller refuses it (chat_parser_selection.h).

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace qvac_grid {

// ReasoningToggleConfig: how a template switches thinking on and off.
struct ReasoningToggleConfig {
  std::optional<std::string> toggle_param;
  std::optional<bool> default_enabled;
  std::optional<std::string> special_case;
  std::optional<std::string> effort_kwarg;

  [[nodiscard]] bool always_on() const { return special_case == "always"; }
  bool operator==(const ReasoningToggleConfig &) const = default;
};

// TemplateDetectionContext: the template source, its detected reasoning mode
// and the tokenizer vocabulary (token strings as the tokenizer spells them).
class TemplateDetectionContext {
 public:
  TemplateDetectionContext(std::string template_source,
                           std::optional<ReasoningToggleConfig> reasoning_config,
                           bool force_reasoning, const std::vector<std::string> &vocabulary);
  ~TemplateDetectionContext();

  [[nodiscard]] bool has_text(std::string_view needle) const;
  [[nodiscard]] bool has_vocab(std::string_view token) const;
  // The pattern matches anywhere in the template; ECMAScript syntax.
  [[nodiscard]] bool has_pattern(const char *pattern, bool ignore_case = false) const;
  // The pattern matches anywhere in some vocabulary entry.
  [[nodiscard]] bool has_vocab_pattern(const char *pattern) const;
  // `param | default(<bool>)` (or `d`) with working-toggle semantics, found
  // on the parsed template.
  [[nodiscard]] bool has_toggle_default_assignment(std::string_view param, bool default_value) const;

  [[nodiscard]] const std::string &source() const noexcept { return template_; }
  [[nodiscard]] const std::optional<ReasoningToggleConfig> &reasoning_config() const noexcept {
    return reasoning_config_;
  }
  [[nodiscard]] bool force_reasoning() const noexcept { return force_reasoning_; }

 private:
  std::string template_;
  std::optional<ReasoningToggleConfig> reasoning_config_;
  bool force_reasoning_;
  std::unordered_set<std::string_view> vocab_;
  const std::vector<std::string> *vocabulary_;
};

// detect_reasoning_pattern: (always-on reasoning, the toggle config) of the
// first matching reasoning-mode rule; (false, nullopt) without a template.
[[nodiscard]] std::pair<bool, std::optional<ReasoningToggleConfig>>
detect_reasoning_pattern(const std::optional<std::string> &template_source);

// The first matching rule's parser name, nullopt if none matches.
[[nodiscard]] std::optional<std::string> detect_reasoning_parser(const TemplateDetectionContext &);
[[nodiscard]] std::optional<std::string> detect_tool_call_parser(const TemplateDetectionContext &);

// The parsers a model architecture implies (config.json architectures[0]
// and model_type).
struct ArchitectureParsers {
  std::string reasoning_parser;
  std::string tool_call_parser;
};
[[nodiscard]] std::optional<ArchitectureParsers>
architecture_auto_parsers(std::string_view architecture, std::string_view model_type);

// What resolve_auto_parsers reads.
struct AutoParserInputs {
  bool reasoning_parser_auto = false;
  bool tool_call_parser_auto = false;
  // --chat-template was given (it must be a readable .jinja file).
  bool explicit_chat_template = false;
  // The template the server renders: the --chat-template file or the
  // checkpoint's; nullopt when there is none.
  std::optional<std::string> chat_template;
  // The tokenizer vocabulary; called only when a template is present.
  std::function<std::vector<std::string>()> vocabulary;
  std::string architecture;  // config.json architectures[0]
  std::string model_type;    // config.json model_type
  // Field names of tokenizer_config.json's response_template, if it has one.
  std::optional<std::vector<std::string>> response_template_fields;
};

struct AutoParserResolution {
  // One entry per flag that was `auto`: the detected parser name, or empty
  // when detection found none (the parser is disabled).
  std::optional<std::string> reasoning_parser;
  std::optional<std::string> tool_call_parser;
  // Where each detected name came from, for error messages.
  std::string reasoning_parser_source;
  std::string tool_call_parser_source;
  // Startup log lines, in order.
  std::vector<std::string> log;
};

// resolve_auto_parsers: the template rules when there is a template, the
// architecture table when there is none, then the tokenizer's
// response_template for anything still unresolved.
[[nodiscard]] AutoParserResolution resolve_auto_parsers(const AutoParserInputs &);

}  // namespace qvac_grid
