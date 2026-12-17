// --reasoning-parser / --tool-call-parser selection: `auto` detection
// (template rules, architecture table, response_template fallback), which an
// omitted flag also selects, `none` and explicit names.
//
// `chat_parser_selection_smoke --probe <checkpoint>...` prints what `auto`
// resolves to for each checkpoint, to compare with SGLang's auto-detection.

#include "qvac_grid/entrypoints/chat_parser_selection.h"
#include "qvac_grid/entrypoints/openai/serving_chat.h"
#include "qvac_grid/model_executor/serving_model_adapter.h"
#include "qvac_grid/parser/template_detection.h"

#include <nlohmann/json.hpp>

#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using qvac_grid::AutoParserInputs;

void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename Call>
std::string error_of(Call call) {
  try {
    call();
  } catch (const std::invalid_argument &error) {
    return error.what();
  }
  return {};
}

// A Qwen3.5-style template: enable_thinking defaults on, XML function calls.
const char *const kQwenTemplate =
    "{%- if tools %}<tools>{{ tools | tojson }}</tools>\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
    "</parameter>\n</function>\n</tool_call>{%- endif %}"
    "{%- for message in messages %}<|im_start|>{{ message.role }}\n"
    "{{ message.content }}<|im_end|>\n{%- endfor %}"
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    "{%- if enable_thinking is defined and enable_thinking is false %}"
    "<think>\n\n</think>\n\n{%- endif %}{%- endif %}";

// A GLM-5.3-style template: always-on reasoning, <arg_key>/<arg_value> calls.
const char *const kGlm53Template =
    "[gMASK]<sop>{%- if tools %}<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key>"
    "<arg_value>{arg-value-1}</arg_value></tool_call>{%- endif %}"
    "Reasoning Effort: {{ reasoning_effort }}"
    "{%- for m in messages %}{{ m.content }}{%- if m.tool_calls %}"
    "{%- for tc in m.tool_calls %}{{- '<tool_call>' + tc.name }}{%- endfor %}"
    "{%- endif %}{%- endfor %}<|assistant|><think>";

AutoParserInputs template_inputs(std::string source, std::vector<std::string> vocabulary = {}) {
  AutoParserInputs inputs;
  inputs.chat_template = std::move(source);
  inputs.vocabulary = [vocabulary] { return vocabulary; };
  return inputs;
}

AutoParserInputs architecture_inputs(std::string architecture, std::string model_type) {
  AutoParserInputs inputs;
  inputs.architecture = std::move(architecture);
  inputs.model_type = std::move(model_type);
  inputs.vocabulary = [] () -> std::vector<std::string> {
    throw std::logic_error("the vocabulary is read only with a template");
  };
  return inputs;
}

qvac_grid::AutoParserResolution resolve_both(AutoParserInputs inputs) {
  inputs.reasoning_parser_auto = true;
  inputs.tool_call_parser_auto = true;
  return qvac_grid::resolve_auto_parsers(inputs);
}

std::optional<qvac_grid::ReasoningToggleConfig> mode_of(const std::string &source) {
  return qvac_grid::detect_reasoning_pattern(source).second;
}

void check_reasoning_modes() {
  using qvac_grid::ReasoningToggleConfig;
  const ReasoningToggleConfig enable_on{"enable_thinking", true, std::nullopt, std::nullopt};
  const ReasoningToggleConfig enable_off{"enable_thinking", false, std::nullopt, std::nullopt};
  require(mode_of(kQwenTemplate) == enable_on, "Qwen template: enable_thinking on by default");
  const auto glm = qvac_grid::detect_reasoning_pattern(std::string(kGlm53Template));
  require(glm.first && glm.second && glm.second->special_case == "always",
          "GLM-5.3 template: always-on reasoning");
  // The default filter, matched on the parsed template.
  require(mode_of("{%- set enable_thinking = enable_thinking | default(false) -%}{{ x }}") ==
              enable_off,
          "default(false) assignment is a default-off toggle");
  require(mode_of("{%- set enable_thinking = enable_thinking | d(false, true) -%}") == enable_off,
          "d(false, true) is a default-off toggle");
  require(mode_of("{%- set x = [enable_thinking | default(true)] -%}") == enable_on,
          "default(true) inside a list literal is found");
  require(!mode_of("{%- set enable_thinking = enable_thinking | default(true, true) -%}"),
          "default(true, true) is not a working toggle");
  require(!mode_of("{# enable_thinking | default(false) #}{{ 'enable_thinking | default(false)' }}"),
          "comments and string literals are not assignments");
  require(!mode_of("{%- set enable_thinking = enable_thinking | default(1) -%}"),
          "a non-boolean default is not a toggle");
  require(mode_of("{% if not thinking is defined %}{% set thinking = false %}{% endif %}") ==
              (ReasoningToggleConfig{"thinking", false, std::nullopt, std::nullopt}),
          "explicit thinking default false");
  require(!mode_of("{{ messages }}"), "a template without a toggle has no reasoning mode");
}

void check_template_rules() {
  const auto qwen = resolve_both(template_inputs(kQwenTemplate));
  require(qwen.reasoning_parser == "qwen3" && qwen.tool_call_parser == "qwen3_coder",
          "Qwen template resolves to qwen3 / qwen3_coder");
  require(qwen.log.size() == 2 &&
              qwen.log[0] == "Auto-detected --reasoning-parser as 'qwen3' from chat template",
          "detection logs the detected parser and its source");
  const auto glm = resolve_both(template_inputs(kGlm53Template));
  require(glm.reasoning_parser == "glm45" && glm.tool_call_parser == "glm47",
          "GLM-5.3 template resolves to glm45 / glm47");
  // Hunyuan's suffixed special tokens are matched in the vocabulary.
  const auto hunyuan = resolve_both(
      template_inputs("{{ messages }}", {"a", "<tool_calls:opensource>", "<tool_sep:opensource>"}));
  require(hunyuan.reasoning_parser == "hunyuan" && hunyuan.tool_call_parser == "hunyuan",
          "vocabulary patterns detect hunyuan");
  // The DeepSeek V4.1 DSML marker in an explicit template.
  const auto v41 = resolve_both(template_inputs("<｜DSML｜ calls>{{ messages }}"));
  require(v41.reasoning_parser == "deepseek-v41" && v41.tool_call_parser == "deepseekv41",
          "V4.1 DSML marker resolves to the V4.1 parsers");
  // A template with no rule disables both parsers.
  const auto none = resolve_both(template_inputs("{{ messages }}"));
  require(none.reasoning_parser == "" && none.tool_call_parser == "" && none.log.size() == 2 &&
              none.log[0] ==
                  "--reasoning-parser=auto specified but could not detect reasoning parser "
                  "from chat template. Disabling reasoning parser.",
          "undetected parsers are disabled with a warning");
  // The template decides when there is one: no architecture fallback.
  auto deepseek_with_template = template_inputs("{{ messages }}");
  deepseek_with_template.architecture = "DeepseekV41ForCausalLM";
  deepseek_with_template.model_type = "deepseek_v41";
  require(resolve_both(deepseek_with_template).reasoning_parser == "",
          "the architecture table applies only without a template");
}

void check_architecture_table() {
  const auto v41 = resolve_both(architecture_inputs("DeepseekV41ForCausalLM", "deepseek_v41"));
  require(v41.reasoning_parser == "deepseek-v41" && v41.tool_call_parser == "deepseekv41" &&
              v41.log.size() == 2 &&
              v41.log[1] == "Auto-detected --tool-call-parser as 'deepseekv41' from model "
                            "architecture 'DeepseekV41ForCausalLM'",
          "V4.1 architecture resolves to deepseek-v41 / deepseekv41");
  require(resolve_both(architecture_inputs("DeepseekV4ForCausalLM", "deepseek_v41"))
                  .reasoning_parser == "deepseek-v41",
          "V4.1 model_type wins over the V4 architecture name");
  const auto v4 = resolve_both(architecture_inputs("DeepseekV4ForCausalLM", "deepseek_v4"));
  require(v4.reasoning_parser == "deepseek-v4" && v4.tool_call_parser == "deepseekv4",
          "V4 architecture resolves to deepseek-v4 / deepseekv4");
  const auto qwen = resolve_both(architecture_inputs("Qwen3_5ForConditionalGeneration", "qwen3_5"));
  require(qwen.reasoning_parser == "" && qwen.tool_call_parser == "",
          "an architecture outside the table disables both parsers");
}

void check_response_template() {
  auto inputs = template_inputs("{{ messages }}");
  inputs.response_template_fields = std::vector<std::string>{"thinking", "content"};
  const auto resolved = resolve_both(inputs);
  require(resolved.reasoning_parser == "response_template" && resolved.tool_call_parser == "",
          "response_template fallback for the fields it defines");
  inputs.explicit_chat_template = true;
  require(resolve_both(inputs).reasoning_parser == "",
          "no response_template fallback with --chat-template");
}

// A GLM-4.5-style template: enable_thinking on by default, the name and
// each argument tag on its own line.
const char *const kGlm45Template =
    "[gMASK]<sop>{%- set enable_thinking = enable_thinking | default(true) -%}"
    "{%- for m in messages %}<|{{ m.role }}|>{{ m.content }}{%- endfor %}<|assistant|>";
const std::vector<std::string> kGlm45Vocabulary{"<tool_call>", "<|user|>", "<arg_key>", "<arg_value>"};

std::function<AutoParserInputs()> architecture_of(std::string architecture, std::string model_type) {
  return [=] { return architecture_inputs(architecture, model_type); };
}

std::function<AutoParserInputs()> template_of(std::string source, std::vector<std::string> vocabulary = {}) {
  return [=] { return template_inputs(source, vocabulary); };
}

bool contains(const std::vector<std::string> &lines, const std::string &needle) {
  for (const auto &line : lines)
    if (line.find(needle) != std::string::npos) return true;
  return false;
}

void check_selection() {
  using qvac_grid::select_chat_parsers;
  const auto never = []() -> AutoParserInputs {
    throw std::logic_error("detection runs only for auto or an omitted flag");
  };
  const auto v41 = qvac_grid::make_serving_model_adapter("DeepseekV41ForCausalLM");
  const auto qwen = qvac_grid::make_serving_model_adapter("Qwen4ExpForConditionalGeneration");

  // Omitted flags select exactly what auto selects, recorded as default auto.
  struct Case {
    const char *label;
    std::function<AutoParserInputs()> inputs;
    const char *reasoning;
    const char *tool_call;
    const char *detected_from;
  };
  const Case cases[] = {
      {"V4.1", architecture_of("DeepseekV41ForCausalLM", "deepseek_v41"), "deepseek-v41", "deepseekv41",
       "model architecture 'DeepseekV41ForCausalLM'"},
      {"V4", architecture_of("DeepseekV4ForCausalLM", "deepseek_v4"), "deepseek-v4", "deepseekv4",
       "model architecture 'DeepseekV4ForCausalLM'"},
      {"Qwen3.8 template", template_of(kQwenTemplate), "qwen3", "qwen3_coder", "chat template"},
      {"GLM-5.3 template", template_of(kGlm53Template), "glm45", "glm47", "chat template"},
      {"GLM-4.5 template", template_of(kGlm45Template, kGlm45Vocabulary), "glm45", "glm45", "chat template"},
  };
  for (const Case &c : cases) {
    const auto omitted = select_chat_parsers("", "", c.inputs);
    const auto automatic = select_chat_parsers("auto", "auto", c.inputs);
    const std::string label = c.label;
    require(omitted.reasoning_parser == c.reasoning && omitted.tool_call_parser == c.tool_call,
            label + ": omitted flags detect " + c.reasoning + " / " + c.tool_call + ", got " +
                omitted.reasoning_parser + " / " + omitted.tool_call_parser);
    require(automatic.reasoning_parser == omitted.reasoning_parser &&
                automatic.tool_call_parser == omitted.tool_call_parser,
            label + ": omitted flags select what auto selects");
    require(omitted.reasoning_provenance.selected_by == "default auto" &&
                omitted.tool_call_provenance.selected_by == "default auto" &&
                automatic.reasoning_provenance.selected_by == "auto" &&
                omitted.tool_call_provenance.detected_from == c.detected_from &&
                omitted.tool_call_provenance.unimplemented.empty(),
            label + ": provenance");
    require(omitted.log.size() == automatic.log.size() + 2 &&
                omitted.log[0] == "--reasoning-parser not given: detecting it as with auto" &&
                omitted.log[1] == "--tool-call-parser not given: detecting it as with auto",
            label + ": omitted flags are logged");
    qvac_grid::validate_chat_parsers({omitted.reasoning_parser, omitted.tool_call_parser});
  }
  const auto v41_default = select_chat_parsers("", "", cases[0].inputs);
  v41->validate_parsers(v41_default.reasoning_parser, v41_default.tool_call_parser);
  const auto glm = qvac_grid::make_serving_model_adapter("Glm5NextForConditionalGeneration");
  const auto glm_default = select_chat_parsers("", "", cases[3].inputs);
  glm->validate_parsers(glm_default.reasoning_parser, glm_default.tool_call_parser);
  const auto undetected = select_chat_parsers("", "", template_of("{{ messages }}"));
  require(undetected.reasoning_parser.empty() && undetected.tool_call_parser.empty() &&
              undetected.tool_call_provenance.detected_from.empty(),
          "nothing detected serves raw output");

  // Omitted: a detected parser QVAC Grid does not implement is served off
  // with a warning naming it; the other parser is unaffected.
  const auto minimax = select_chat_parsers("", "", architecture_of("MiniMaxM2ForCausalLM", "minimax_m2"));
  require(minimax.reasoning_parser == "minimax" && minimax.tool_call_parser.empty() &&
              minimax.tool_call_provenance.unimplemented == "minimax-m2" &&
              minimax.reasoning_provenance.unimplemented.empty(),
          "omitted flag: unimplemented tool-call parser served off");
  require(contains(minimax.log, "WARNING: --tool-call-parser not given and detection found 'minimax-m2' "
                                "from model architecture 'MiniMaxM2ForCausalLM', which QVAC Grid does not "
                                "implement"),
          "omitted flag: the unimplemented parser is logged as a warning");
  const auto hunyuan = select_chat_parsers(
      "", "", template_of("{{ messages }}", {"a", "<tool_calls:opensource>", "<tool_sep:opensource>"}));
  require(hunyuan.reasoning_parser.empty() && hunyuan.tool_call_parser.empty() &&
              hunyuan.reasoning_provenance.unimplemented == "hunyuan" &&
              hunyuan.tool_call_provenance.unimplemented == "hunyuan",
          "omitted flags: both unimplemented parsers served off");
  // Explicit auto: the same detection is refused, naming the parser.
  const auto refused = error_of([&] {
    (void)select_chat_parsers("auto", "", architecture_of("MiniMaxM2ForCausalLM", "minimax_m2"));
  });
  require(refused.empty(), "explicit reasoning auto with an implemented parser is accepted");
  const auto tool_refused = error_of([&] {
    (void)select_chat_parsers("", "auto", architecture_of("MiniMaxM2ForCausalLM", "minimax_m2"));
  });
  require(tool_refused.find("--tool-call-parser auto detected 'minimax-m2' from model architecture") == 0,
          "explicit auto refuses an unimplemented parser: " + tool_refused);
  const auto reasoning_refused = error_of([&] {
    (void)select_chat_parsers(
        "auto", "none", template_of("{{ messages }}", {"<tool_calls:opensource>", "<tool_sep:opensource>"}));
  });
  require(reasoning_refused.find("--reasoning-parser auto detected 'hunyuan' from chat template") == 0,
          "explicit reasoning auto refuses an unimplemented parser: " + reasoning_refused);

  // none and explicit names: no detection.
  const auto raw = select_chat_parsers("none", "none", never);
  require(raw.reasoning_parser.empty() && raw.tool_call_parser.empty() && raw.log.empty() &&
              raw.reasoning_provenance.selected_by == "none",
          "none serves raw output");
  const auto mixed = select_chat_parsers("deepseek-v41", "none", never);
  require(mixed.reasoning_parser == "deepseek-v41" && mixed.tool_call_parser.empty() &&
              mixed.reasoning_provenance.selected_by == "flag",
          "explicit name and none apply independently");
  v41->validate_parsers(mixed.reasoning_parser, mixed.tool_call_parser);
  const auto qwen_explicit = select_chat_parsers("qwen3", "qwen3_coder", never);
  require(qwen_explicit.reasoning_parser == "qwen3" && qwen_explicit.tool_call_parser == "qwen3_coder",
          "explicit names are kept");
  qwen->validate_parsers(qwen_explicit.reasoning_parser, qwen_explicit.tool_call_parser);
  const auto unknown = select_chat_parsers("nonexistent", "none", never);
  require(!error_of([&] {
             qvac_grid::validate_chat_parsers({unknown.reasoning_parser, unknown.tool_call_parser});
           }).empty(),
          "an unknown parser name is refused");
  // A detected DeepSeek parser next to another family's explicit parser is
  // refused by the adapter.
  const auto clash = select_chat_parsers("", "qwen3_coder", cases[0].inputs);
  require(clash.reasoning_parser == "deepseek-v41" &&
              !error_of([&] { v41->validate_parsers(clash.reasoning_parser, clash.tool_call_parser); }).empty(),
          "a detected DeepSeek parser cannot be mixed with other parsers");

  // /server_info chat_parsers.
  const auto record = qvac_grid::chat_parser_selection_json(minimax);
  const auto &tool = record.at("tool_call_parser");
  require(tool.at("value").is_null() && tool.at("selected_by").string() == "default auto" &&
              tool.at("unimplemented").string() == "minimax-m2" &&
              tool.at("detected_from").string() == "model architecture 'MiniMaxM2ForCausalLM'" &&
              record.at("reasoning_parser").at("value").string() == "minimax",
          "server_info chat_parsers record");
}

int probe(int argc, char **argv) {
  for (int i = 2; i < argc; ++i) {
    const std::filesystem::path directory(argv[i]);
    std::ifstream config_file(directory / "config.json");
    const auto config = nlohmann::json::parse(config_file);
    const std::string architecture = config.at("architectures").at(0).get<std::string>();
    const auto adapter = qvac_grid::make_serving_model_adapter(architecture, directory);
    auto inputs = qvac_grid::chat_parser_detection_inputs(directory, *adapter, false);
    const auto resolved = resolve_both(std::move(inputs));
    nlohmann::json row{{"model", directory.filename().string()},
                       {"reasoning_parser", resolved.reasoning_parser.value_or("")},
                       {"tool_call_parser", resolved.tool_call_parser.value_or("")},
                       {"log", resolved.log}};
    const auto omitted = qvac_grid::select_chat_parsers("", "", [&] {
      return qvac_grid::chat_parser_detection_inputs(directory, *adapter, false);
    });
    row["omitted_reasoning_parser"] = omitted.reasoning_parser;
    row["omitted_tool_call_parser"] = omitted.tool_call_parser;
    std::cout << row.dump() << '\n';
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc > 1 && std::strcmp(argv[1], "--probe") == 0) return probe(argc, argv);
    check_reasoning_modes();
    check_template_rules();
    check_architecture_table();
    check_response_template();
    check_selection();
  } catch (const std::exception &error) {
    std::cerr << "chat_parser_selection_smoke: " << error.what() << '\n';
    return 1;
  }
  std::cout << "chat parser selection smoke passed\n";
  return 0;
}
