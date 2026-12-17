// The reasoning-mode, reasoning-parser and tool-call-parser rule tables, the
// architecture table and resolve_auto_parsers. The first matching rule wins,
// so every rule is kept, also those naming parsers QVAC Grid does not
// implement: dropping one would let a later rule claim that template.

#include "qvac_grid/parser/template_detection.h"

#include <jinja/lexer.h>
#include <jinja/parser.h>
#include <jinja/runtime.h>

#include <algorithm>
#include <exception>
#include <regex>
#include <string>
#include <utility>

namespace qvac_grid {
namespace {

using Context = TemplateDetectionContext;
using Predicate = bool (*)(const Context &);

struct DetectionRule {
  std::string_view name;
  std::string_view value;
  Predicate predicate;
};

ReasoningToggleConfig special(std::string_view name) {
  ReasoningToggleConfig config;
  config.special_case = std::string(name);
  return config;
}

ReasoningToggleConfig toggle(std::string_view param, bool enabled,
                             std::optional<std::string> effort_kwarg = std::nullopt) {
  ReasoningToggleConfig config;
  config.toggle_param = std::string(param);
  config.default_enabled = enabled;
  config.effort_kwarg = std::move(effort_kwarg);
  return config;
}

bool config_is(const Context &ctx, const ReasoningToggleConfig &expected) {
  return ctx.reasoning_config() == expected;
}

// `second` matches at or after the end of the leftmost match of `first`,
// with any text (newlines included) in between. Both patterns match at most
// one length at a given start, so the leftmost match of the first decides.
bool followed_by(const std::string &text, const char *first, const char *second) {
  std::smatch match;
  if (!std::regex_search(text, match, std::regex(first))) return false;
  const auto rest = text.cbegin() + match.position(0) + match.length(0);
  return std::regex_search(rest, text.cend(), std::regex(second));
}

// `needle` occurs somewhere not directly after `before` (a lookbehind, which
// ECMAScript std::regex lacks).
bool has_text_not_after(const std::string &text, std::string_view needle, char before) {
  for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1))
    if (at == 0 || text[at - 1] != before) return true;
  return false;
}

// `shape` with each 'P' replaced by the toggle parameter (enable_thinking or
// thinking).
std::string pattern(std::string_view shape, std::string_view param) {
  std::string out;
  for (std::size_t at = 0; at < shape.size(); ++at) {
    if (shape[at] == 'P') out += param;
    else out += shape[at];
  }
  return out;
}

bool toggle_default_false(const Context &ctx, std::string_view param) {
  const std::string &text = ctx.source();
  return followed_by(text, pattern(R"(\{%\s*if\s+not\s+P\s+is\s+defined\s*%\})", param).c_str(),
                     pattern(R"(\{%\s*set\s+P\s*=\s*(?:false|False)\s*%\})", param).c_str()) ||
         ctx.has_toggle_default_assignment(param, false);
}

bool toggle_default_true(const Context &ctx, std::string_view param) {
  const std::string &text = ctx.source();
  return followed_by(text, pattern(R"(\{%\s*if\s+not\s+P\s+is\s+defined\s*%\})", param).c_str(),
                     pattern(R"(\{%\s*set\s+P\s*=\s*(?:true|True)\s*%\})", param).c_str()) ||
         ctx.has_pattern(
             pattern(R"(set\s+P\s*=\s*P\s+if\s+P\s+is\s+defined\s+else\s+(?:true|True))", param)
                 .c_str()) ||
         ctx.has_pattern(
             pattern(R"(P\s+is\s+defined\s+and\s+(?:P\s+is\s+false|not\s+P))", param).c_str()) ||
         ctx.has_pattern(pattern(R"(P\s+is\s+not\s+defined\s+or\s+P)", param).c_str()) ||
         ctx.has_pattern(pattern(R"(namespace\([^)]*P\s*=\s*true)", param).c_str()) ||
         ctx.has_toggle_default_assignment(param, true);
}

// ---------------------------------------------------------------------------
// Reasoning mode rules
// ---------------------------------------------------------------------------

bool is_glm53(const Context &ctx);

struct ReasoningModeRule {
  std::string_view name;
  ReasoningToggleConfig value;
  Predicate predicate;
};

const std::vector<ReasoningModeRule> &reasoning_mode_rules() {
  static const std::vector<ReasoningModeRule> rules{
      {"k2_v3_reasoning_effort", special("always"),
       [](const Context &ctx) {
         return ctx.has_text("<ifm|think>") && ctx.has_text("<ifm|think_fast>") &&
                ctx.has_text("reasoning_effort");
       }},
      {"gpt_oss_channel_markers", special("always"),
       [](const Context &ctx) { return ctx.has_text("<|channel|>"); }},
      {"force_reasoning_pattern", special("always"),
       [](const Context &ctx) {
         return ctx.has_pattern(R"(<\|im_start\|>assistant\\n<think>\\n)") &&
                !ctx.has_text("enable_thinking") && !ctx.has_text("thinking");
       }},
      {"glm53_always_think", special("always"), [](const Context &ctx) { return is_glm53(ctx); }},
      {"mistral_reasoning_effort", special("mistral"),
       [](const Context &ctx) {
         return ctx.has_text("reasoning_effort") && ctx.has_text("[THINK]");
       }},
      {"hunyuan_reasoning_effort", special("hunyuan_effort"),
       [](const Context &ctx) {
         return ctx.has_text("reasoning_effort") && ctx.has_text("reasoning_mode_token") &&
                ctx.has_text("no_think");
       }},
      {"explicit_enable_thinking_default_false", toggle("enable_thinking", false),
       [](const Context &ctx) { return toggle_default_false(ctx, "enable_thinking"); }},
      {"nemotron_3_super_low_effort", toggle("enable_thinking", true, "low_effort"),
       [](const Context &ctx) {
         return ctx.has_text("low_effort") && ctx.has_text("truncate_history_thinking");
       }},
      {"enable_thinking_default_true", toggle("enable_thinking", true),
       [](const Context &ctx) { return toggle_default_true(ctx, "enable_thinking"); }},
      {"explicit_thinking_default_false", toggle("thinking", false),
       [](const Context &ctx) { return toggle_default_false(ctx, "thinking"); }},
      {"thinking_default_true", toggle("thinking", true),
       [](const Context &ctx) { return toggle_default_true(ctx, "thinking"); }},
  };
  return rules;
}

// ---------------------------------------------------------------------------
// Shared predicates for model-family detection
// ---------------------------------------------------------------------------

bool toggle_enable_thinking_on(const Context &ctx) {
  const auto &config = ctx.reasoning_config();
  return config && config->toggle_param == "enable_thinking" && config->default_enabled == true;
}

bool is_apertus2509(const Context &ctx) { return ctx.has_vocab("<|inner_prefix|>"); }
bool is_gemma4(const Context &ctx) { return ctx.has_text("<|channel>"); }
bool is_kimi(const Context &ctx) { return ctx.has_text("◁think▷"); }
bool is_interns1(const Context &ctx) {
  return ctx.has_text("default_thinking_sys") && config_is(ctx, toggle("enable_thinking", true));
}
bool is_mistral(const Context &ctx) {
  return ctx.reasoning_config() && ctx.reasoning_config()->special_case == "mistral";
}
bool is_beam(const Context &ctx) {
  return ctx.has_text("<|channel|>") && ctx.has_text("<rfl:parameter");
}
bool is_gpt_oss(const Context &ctx) { return ctx.has_text("<|channel|>"); }
bool is_kimi_k2(const Context &ctx) { return ctx.has_vocab("<|tool_calls_section_begin|>"); }
bool is_k2_v3(const Context &ctx) {
  return ctx.has_text("<ifm|think>") && ctx.has_text("<ifm|tool_calls>") &&
         ctx.has_text("<ifm|tool_call>");
}
bool is_granite_thinking_parser(const Context &ctx) {
  return ctx.has_text("truncate_history_thinking") && ctx.has_text("defer_loading") &&
         toggle_enable_thinking_on(ctx);
}
bool is_nemotron_3(const Context &ctx) {
  return ctx.has_text("truncate_history_thinking") && toggle_enable_thinking_on(ctx);
}
bool is_glm45(const Context &ctx) {
  return (ctx.has_text("[gMASK]<sop>") || has_text_not_after(ctx.source(), "/nothink", '<') ||
          has_text_not_after(ctx.source(), "/think", '<')) &&
         ctx.has_vocab("<tool_call>") && config_is(ctx, toggle("enable_thinking", true)) &&
         (ctx.has_vocab("<|user|>") || ctx.has_vocab("<|endoftext|>"));
}
bool is_glm53(const Context &ctx) {
  return ctx.has_text("[gMASK]<sop>") && ctx.has_text("Reasoning Effort:") &&
         !ctx.has_text("enable_thinking") && ctx.has_text("<tool_call>") &&
         ctx.has_text("<arg_key>") && ctx.has_text("<arg_value>");
}
bool is_glm_family(const Context &ctx) { return is_glm45(ctx) || is_glm53(ctx); }
bool is_glm47(const Context &ctx) {
  return is_glm_family(ctx) &&
         ctx.has_pattern(R"(\{\{[-\s]*['"]<tool_call>['"]\s*[+~]\s*tc\.name)");
}
bool is_xml_kv_tool_call(const Context &ctx) {
  return ctx.has_vocab("<arg_key>") && ctx.has_vocab("<arg_value>");
}
bool is_deepseek_v31(const Context &ctx) {
  return ctx.has_text("<｜tool▁calls▁begin｜>") && ctx.has_text("<｜tool▁sep｜>");
}
bool is_deepseek_v32(const Context &ctx) { return ctx.has_text("<｜DSML｜function_calls>"); }
bool is_deepseek_v4(const Context &ctx) { return ctx.has_text("<｜DSML｜tool_calls>"); }
bool is_deepseek_v41(const Context &ctx) { return ctx.has_text("<｜DSML｜ calls>"); }
bool is_hunyuan(const Context &ctx) {
  // The Hy3 tokenizer may suffix each special token (<tool_calls:opensource>).
  const bool calls =
      ctx.has_text("<tool_calls>") || ctx.has_vocab_pattern(R"(^<tool_calls(?::[^>]+)?>$)");
  const bool sep =
      ctx.has_text("<tool_sep>") || ctx.has_vocab_pattern(R"(^<tool_sep(?::[^>]+)?>$)");
  return (calls && sep) ||
         (calls && config_is(ctx, special("hunyuan_effort")) &&
          ctx.has_vocab_pattern(R"(^<arg_key(?::[^>]+)?>$)") &&
          ctx.has_vocab_pattern(R"(^<arg_value(?::[^>]+)?>$)")) ||
         (ctx.has_text("reasoning_effort") && ctx.has_text("interleaved_thinking"));
}
bool is_poolside_v1(const Context &ctx) {
  const bool tool_format =
      ctx.has_text("<arg_key>") && ctx.has_text("<arg_value>") &&
      (ctx.has_text("unescaped XML-like object") ||
       ctx.has_text("All available function signatures are listed below"));
  return tool_format ||
         (config_is(ctx, toggle("enable_thinking", false)) && !is_hunyuan(ctx) &&
          (ctx.has_text("<arg_key>") || ctx.has_vocab("<arg_key>")) &&
          (ctx.has_text("<arg_value>") || ctx.has_vocab("<arg_value>")));
}
bool is_mimo(const Context &ctx) { return config_is(ctx, toggle("enable_thinking", false)); }
bool is_minimax(const Context &ctx) { return ctx.has_text("<minimax:tool_call>"); }
bool is_minimax_m3(const Context &ctx) {
  return ctx.has_text("<mm:think>") || ctx.has_text("]<]minimax[>[");
}
bool is_minicpm5(const Context &ctx) {
  if (ctx.has_vocab("<function") && ctx.has_vocab("<param")) return true;
  return ctx.has_pattern(R"(<function\s+name=)") && ctx.has_pattern(R"(<param\s+name=)");
}
bool is_lfm2(const Context &ctx) {
  return (ctx.has_text("<|tool_call_start|>") || ctx.has_vocab("<|tool_call_start|>")) &&
         (ctx.has_text("<|tool_call_end|>") || ctx.has_vocab("<|tool_call_end|>"));
}
bool is_qwen3_coder(const Context &ctx) {
  return ctx.has_text("<function=") && ctx.has_text("<parameter=");
}
bool is_step3p5(const Context &ctx) {
  return ctx.has_pattern(R"(Step-?3(?:\.|p)?[57])", true) ||
         (ctx.has_text("reasoning_effort") && ctx.has_text("Reasoning: ") && is_qwen3_coder(ctx));
}
bool is_step3(const Context &ctx) {
  return ctx.has_text("<steptml:invoke") ||
         (ctx.has_text("<｜tool_calls_begin｜>") && ctx.has_text("<｜tool_sep｜>"));
}
bool is_qwen3(const Context &ctx) { return config_is(ctx, toggle("enable_thinking", true)); }
bool is_ling3(const Context &ctx) {
  return ctx.has_text("<role>SYSTEM</role>") && ctx.has_text("<role>ASSISTANT</role>") &&
         ctx.has_text("<|role_end|>") && ctx.has_text("<arg_key>") && ctx.has_text("<arg_value>");
}
bool is_deepseek_v3(const Context &ctx) { return config_is(ctx, toggle("thinking", false)); }
bool is_deepseek_r1(const Context &ctx) { return ctx.force_reasoning(); }
bool is_deepseek_r1_think_tags(const Context &ctx) {
  return !is_lfm2(ctx) && (ctx.has_text("<think>") || ctx.has_text("</think>"));
}
bool is_gigachat35(const Context &ctx) { return ctx.has_text("<｜GCML｜tool_calls>"); }
bool is_iquest_q1(const Context &ctx) { return ctx.has_text("<|iquest_assistant|>"); }
bool is_granite_toolcall_parser(const Context &ctx) {
  return is_granite_thinking_parser(ctx) && is_qwen3_coder(ctx);
}

// ---------------------------------------------------------------------------
// Reasoning parser and tool-call parser rules
// ---------------------------------------------------------------------------

constexpr DetectionRule kReasoningParserRules[] = {
    {"iquest_q1", "iquest_q1", is_iquest_q1},
    {"k2_horizon", "k2_horizon", is_k2_v3},
    {"apertus2509", "apertus2509", is_apertus2509},
    {"gemma4", "gemma4", is_gemma4},
    {"kimi", "kimi", is_kimi},
    {"interns1", "interns1", is_interns1},
    {"mistral", "mistral", is_mistral},
    {"beam", "beam", is_beam},
    {"gpt_oss", "gpt-oss", is_gpt_oss},
    {"kimi_k2", "kimi_k2", is_kimi_k2},
    {"granite_thinking_parser", "granite_thinking_parser", is_granite_thinking_parser},
    {"nemotron_3", "nemotron_3", is_nemotron_3},
    {"glm45", "glm45", is_glm_family},
    {"hunyuan", "hunyuan", is_hunyuan},
    {"poolside_v1", "poolside_v1", is_poolside_v1},
    {"mimo", "mimo", is_mimo},
    {"minimax_m3", "minimax-m3", is_minimax_m3},
    {"minimax", "minimax", is_minimax},
    {"step3p5", "step3p5", is_step3p5},
    {"step3", "step3", is_step3},
    {"ling3", "ling3", is_ling3},
    {"qwen3", "qwen3", is_qwen3},
    {"deepseek_v41", "deepseek-v41", is_deepseek_v41},
    {"deepseek_v4", "deepseek-v4", is_deepseek_v4},
    {"deepseek_v3", "deepseek-v3", is_deepseek_v3},
    {"gigachat35", "gigachat35", is_gigachat35},
    {"deepseek_r1_force", "deepseek-r1", is_deepseek_r1},
    {"deepseek_r1_think_tags", "deepseek-r1", is_deepseek_r1_think_tags},
};

constexpr DetectionRule kToolCallParserRules[] = {
    {"iquest_q1", "iquest_q1", is_iquest_q1},
    {"gigachat35", "gigachat35", is_gigachat35},
    {"k2_horizon", "k2_horizon", is_k2_v3},
    {"apertus2509", "apertus2509", is_apertus2509},
    {"gemma4", "gemma4", is_gemma4},
    {"beam", "beam", is_beam},
    {"gpt_oss", "gpt-oss", is_gpt_oss},
    {"kimi_k2", "kimi_k2", is_kimi_k2},
    {"minimax_m3", "minimax-m3", is_minimax_m3},
    {"minimax", "minimax-m2", is_minimax},
    {"interns1", "interns1", is_interns1},
    {"mistral", "mistral", is_mistral},
    {"deepseek_v41", "deepseekv41", is_deepseek_v41},
    {"deepseek_v4", "deepseekv4", is_deepseek_v4},
    {"deepseek_v32", "deepseekv32", is_deepseek_v32},
    {"deepseek_v31", "deepseekv31", is_deepseek_v31},
    {"lfm2", "lfm2", is_lfm2},
    {"glm47", "glm47", is_glm47},
    {"glm45", "glm45", is_glm_family},
    {"minicpm5", "minicpm5", is_minicpm5},
    {"hunyuan", "hunyuan", is_hunyuan},
    {"poolside_v1", "poolside_v1", is_poolside_v1},
    {"step3p5", "step3p5", is_step3p5},
    {"step3", "step3", is_step3},
    {"ling3", "ling3", is_ling3},
    {"xml_kv_tool_call", "glm45", is_xml_kv_tool_call},
    {"mimo", "mimo", is_mimo},
    {"granite_toolcall_parser", "granite_toolcall_parser", is_granite_toolcall_parser},
    {"qwen3_coder", "qwen3_coder", is_qwen3_coder},
    {"qwen", "qwen", is_qwen3},
    {"deepseek_v3", "deepseekv3", is_deepseek_v3},
    {"deepseek_r1", "deepseekv3", is_deepseek_r1},
};

// match_rules: a rule whose predicate throws is skipped.
template <std::size_t N>
std::optional<std::string> match_rules(const Context &ctx, const DetectionRule (&rules)[N]) {
  for (const DetectionRule &rule : rules) {
    try {
      if (rule.predicate(ctx)) return std::string(rule.value);
    } catch (const std::exception &) {
    }
  }
  return std::nullopt;
}

// The literal run after a leading '^', used to skip vocabulary entries that
// cannot match before running the regex.
std::string anchored_prefix(std::string_view pattern) {
  if (pattern.empty() || pattern.front() != '^') return {};
  std::string prefix;
  for (const char c : pattern.substr(1)) {
    if (std::string_view(R"(\.^$|?*+()[]{})").find(c) != std::string_view::npos) break;
    prefix += c;
  }
  return prefix;
}

// Calls `visit` on every node of the parsed template, including the members
// of list, tuple and dict literals.
template <typename Visit>
void walk(jinja::statement *node, jinja::context &ctx, Visit &visit) {
  if (node == nullptr) return;
  visit(node);
  if (auto *list = dynamic_cast<jinja::array_literal *>(node)) {
    for (const auto &item : list->val) walk(item.get(), ctx, visit);
  } else if (auto *tuple = dynamic_cast<jinja::tuple_literal *>(node)) {
    for (const auto &item : tuple->val) walk(item.get(), ctx, visit);
  } else if (auto *dict = dynamic_cast<jinja::object_literal *>(node)) {
    for (const auto &[key, value] : dict->val) {
      walk(key.get(), ctx, visit);
      walk(value.get(), ctx, visit);
    }
  } else {
    node->visit(ctx);
  }
}

// A Jinja constant: the boolean and none names, numbers and strings.
std::optional<bool> constant_truth(const jinja::statement *node) {
  if (const auto *name = dynamic_cast<const jinja::identifier *>(node)) {
    if (name->val == "true" || name->val == "True") return true;
    if (name->val == "false" || name->val == "False" || name->val == "none" ||
        name->val == "None")
      return false;
    return std::nullopt;
  }
  if (const auto *value = dynamic_cast<const jinja::integer_literal *>(node)) return value->val != 0;
  if (const auto *value = dynamic_cast<const jinja::float_literal *>(node)) return value->val != 0.0;
  if (const auto *value = dynamic_cast<const jinja::string_literal *>(node)) return !value->val.empty();
  return std::nullopt;
}

std::optional<bool> boolean_constant(const jinja::statement *node) {
  const auto *name = dynamic_cast<const jinja::identifier *>(node);
  if (name == nullptr) return std::nullopt;
  if (name->val == "true" || name->val == "True") return true;
  if (name->val == "false" || name->val == "False") return false;
  return std::nullopt;
}

// One `param | default(...)` filter with a boolean default and working
// toggle semantics (see has_toggle_default_assignment).
bool toggle_default_filter(const jinja::filter_expression &filter, std::string_view param,
                           bool default_value) {
  const auto *operand = dynamic_cast<const jinja::identifier *>(filter.operand.get());
  if (operand == nullptr || operand->val != param) return false;
  const auto *call = dynamic_cast<const jinja::call_expression *>(filter.filter.get());
  if (call == nullptr) return false;  // `| default` without arguments
  const auto *callee = dynamic_cast<const jinja::identifier *>(call->callee.get());
  if (callee == nullptr || (callee->val != "default" && callee->val != "d")) return false;
  std::vector<const jinja::statement *> args;
  const jinja::statement *boolean_kwarg = nullptr;
  for (const auto &arg : call->args) {
    if (dynamic_cast<const jinja::spread_expression *>(arg.get()) != nullptr) return false;
    if (const auto *kwarg = dynamic_cast<const jinja::keyword_argument_expression *>(arg.get())) {
      const auto *key = dynamic_cast<const jinja::identifier *>(kwarg->key.get());
      if (key != nullptr && key->val == "boolean") boolean_kwarg = kwarg->val.get();
      continue;
    }
    args.push_back(arg.get());
  }
  if (args.empty()) return false;
  const auto value = boolean_constant(args.front());
  if (!value) return false;
  const jinja::statement *boolean_arg = args.size() > 1 ? args[1] : boolean_kwarg;
  bool boolean_mode = false;
  if (boolean_arg != nullptr) {
    const auto truth = constant_truth(boolean_arg);
    if (!truth) return false;
    boolean_mode = *truth;
  }
  // default(true, true) replaces an explicit false: not a working toggle.
  if (boolean_mode && *value) return false;
  return *value == default_value;
}

}  // namespace

TemplateDetectionContext::TemplateDetectionContext(
    std::string template_source, std::optional<ReasoningToggleConfig> reasoning_config,
    bool force_reasoning, const std::vector<std::string> &vocabulary)
    : template_(std::move(template_source)),
      reasoning_config_(std::move(reasoning_config)),
      force_reasoning_(force_reasoning),
      vocabulary_(&vocabulary) {
  vocab_.reserve(vocabulary.size());
  for (const std::string &token : vocabulary)
    if (!token.empty()) vocab_.insert(token);
}

TemplateDetectionContext::~TemplateDetectionContext() = default;

bool TemplateDetectionContext::has_text(std::string_view needle) const {
  return template_.find(needle) != std::string::npos;
}

bool TemplateDetectionContext::has_vocab(std::string_view token) const {
  return vocab_.contains(token);
}

bool TemplateDetectionContext::has_pattern(const char *pattern, bool ignore_case) const {
  auto flags = std::regex::ECMAScript;
  if (ignore_case) flags |= std::regex::icase;
  return std::regex_search(template_, std::regex(pattern, flags));
}

bool TemplateDetectionContext::has_vocab_pattern(const char *pattern) const {
  const std::regex compiled(pattern);
  const std::string prefix = anchored_prefix(pattern);
  for (const std::string &token : *vocabulary_) {
    if (token.empty() || !token.starts_with(prefix)) continue;
    if (std::regex_search(token, compiled)) return true;
  }
  return false;
}

bool TemplateDetectionContext::has_toggle_default_assignment(std::string_view param,
                                                             bool default_value) const {
  try {
    jinja::program program = jinja::parse_from_tokens(jinja::lexer{}.tokenize(template_));
    bool found = false;
    jinja::context ctx;
    auto visit = [&](jinja::statement *node) {
      if (const auto *filter = dynamic_cast<const jinja::filter_expression *>(node))
        found = found || toggle_default_filter(*filter, param, default_value);
    };
    ctx.visitor = [&](bool, jinja::statement *, std::vector<jinja::visitor_pair> fields) {
      for (const auto &field : fields)
        for (jinja::statement *child : field.second) walk(child, ctx, visit);
    };
    for (auto &statement : program.body) walk(statement.get(), ctx, visit);
    return found;
  } catch (const std::exception &) {
    // A template the parser rejects has no detectable assignment.
    return false;
  }
}

std::pair<bool, std::optional<ReasoningToggleConfig>>
detect_reasoning_pattern(const std::optional<std::string> &template_source) {
  if (!template_source) return {false, std::nullopt};
  static const std::vector<std::string> kNoVocabulary;
  const Context ctx(*template_source, std::nullopt, false, kNoVocabulary);
  for (const ReasoningModeRule &rule : reasoning_mode_rules())
    if (rule.predicate(ctx)) return {rule.value.always_on(), rule.value};
  return {false, std::nullopt};
}

std::optional<std::string> detect_reasoning_parser(const TemplateDetectionContext &ctx) {
  return match_rules(ctx, kReasoningParserRules);
}

std::optional<std::string> detect_tool_call_parser(const TemplateDetectionContext &ctx) {
  return match_rules(ctx, kToolCallParserRules);
}

std::optional<ArchitectureParsers> architecture_auto_parsers(std::string_view arch,
                                                             std::string_view model_type) {
  const auto contains = [&](std::string_view needle) {
    return arch.find(needle) != std::string_view::npos;
  };
  if (contains("KimiK3") || model_type == "kimi_k3") return ArchitectureParsers{"kimi_k3", "kimi_k3"};
  if (arch == "IQuestQ1ForCausalLM") return ArchitectureParsers{"iquest_q1", "iquest_q1"};
  if (arch == "BailingMoeV3ForCausalLM" || arch == "BailingMoeV3VLForConditionalGeneration" ||
      model_type == "bailing_hybrid" || model_type == "bailing_moe_v3_vl")
    return ArchitectureParsers{"ling3", "ling3"};
  // V4.1 is checked first and by model_type too: V4.1 configs may carry the
  // V4 architecture name.
  if (model_type == "deepseek_v41" || contains("DeepseekV41"))
    return ArchitectureParsers{"deepseek-v41", "deepseekv41"};
  if (contains("DeepseekV4")) return ArchitectureParsers{"deepseek-v4", "deepseekv4"};
  if (contains("DeepseekV3")) return ArchitectureParsers{"deepseek-v3", "deepseekv32"};
  if (arch == "MiniMaxM3SparseForCausalLM" || arch == "MiniMaxM3SparseForConditionalGeneration" ||
      model_type == "minimax_m3" || model_type == "minimax_m3_vl")
    return ArchitectureParsers{"minimax-m3", "minimax-m3"};
  if (arch == "MiniMaxM2ForCausalLM" || model_type == "minimax_m2")
    return ArchitectureParsers{"minimax", "minimax-m2"};
  return std::nullopt;
}

AutoParserResolution resolve_auto_parsers(const AutoParserInputs &inputs) {
  AutoParserResolution result;
  if (!inputs.reasoning_parser_auto && !inputs.tool_call_parser_auto) return result;
  struct Field {
    bool needed;
    std::optional<std::string> *value;
    std::string *source;
    std::string_view flag;
    std::string_view label;
    std::string_view response_field;
  };
  Field fields[] = {
      {inputs.reasoning_parser_auto, &result.reasoning_parser, &result.reasoning_parser_source,
       "--reasoning-parser", "reasoning parser", "thinking"},
      {inputs.tool_call_parser_auto, &result.tool_call_parser, &result.tool_call_parser_source,
       "--tool-call-parser", "tool-call parser", "tool_calls"},
  };
  std::vector<std::string> vocabulary;
  if (!inputs.chat_template) {
    // No template to read: the architecture decides.
    if (const auto parsers = architecture_auto_parsers(inputs.architecture, inputs.model_type)) {
      const std::string names[] = {parsers->reasoning_parser, parsers->tool_call_parser};
      for (std::size_t i = 0; i < 2; ++i) {
        if (!fields[i].needed) continue;
        *fields[i].value = names[i];
        *fields[i].source = "model architecture '" + inputs.architecture + "'";
        result.log.push_back("Auto-detected " + std::string(fields[i].flag) + " as '" +
                             names[i] + "' from model architecture '" + inputs.architecture + "'");
      }
    }
  } else {
    if (inputs.vocabulary) vocabulary = inputs.vocabulary();
    const auto [force_reasoning, reasoning_config] = detect_reasoning_pattern(inputs.chat_template);
    const Context ctx(*inputs.chat_template, reasoning_config, force_reasoning, vocabulary);
    const std::optional<std::string> detected[] = {
        fields[0].needed ? detect_reasoning_parser(ctx) : std::nullopt,
        fields[1].needed ? detect_tool_call_parser(ctx) : std::nullopt};
    for (std::size_t i = 0; i < 2; ++i) {
      if (!fields[i].needed || !detected[i]) continue;
      *fields[i].value = *detected[i];
      *fields[i].source = "chat template";
      result.log.push_back("Auto-detected " + std::string(fields[i].flag) + " as '" +
                           *detected[i] + "' from chat template");
    }
  }
  // Still unresolved: the tokenizer configuration's response_template, when
  // no --chat-template replaces the checkpoint's. Its fields are not
  // validated: QVAC Grid has no response_template parser, so the caller
  // refuses this name either way.
  if (!inputs.explicit_chat_template && inputs.response_template_fields) {
    for (Field &field : fields) {
      if (!field.needed || field.value->has_value()) continue;
      const auto &names = *inputs.response_template_fields;
      if (std::find(names.begin(), names.end(), field.response_field) == names.end()) continue;
      *field.value = "response_template";
      *field.source = "tokenizer configuration";
      result.log.push_back("Auto-detected " + std::string(field.flag) +
                           " as 'response_template' from tokenizer configuration");
    }
  }
  for (Field &field : fields) {
    if (!field.needed || field.value->has_value()) continue;
    *field.value = std::string();
    result.log.push_back(std::string(field.flag) + "=auto specified but could not detect " +
                         std::string(field.label) + " from chat template. Disabling " +
                         std::string(field.label) + ".");
  }
  return result;
}

}  // namespace qvac_grid
