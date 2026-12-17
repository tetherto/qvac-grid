#include "qvac_grid/entrypoints/chat_parser_selection.h"

#include "qvac_grid/function_call/function_call_parser.h"
#include "qvac_grid/model_executor/serving_model_adapter.h"
#include "qvac_grid/parser/reasoning_parser.h"
#include "qvac_grid/tokenization/tokenizer.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <stdexcept>

namespace qvac_grid {
namespace {

std::string joined(const std::vector<std::string> &names) {
  std::string out;
  for (const auto &name : names) out += (out.empty() ? "" : ", ") + name;
  return out;
}

nlohmann::json read_json(const std::filesystem::path &path) {
  std::ifstream input(path);
  if (!input) return nlohmann::json();
  try {
    return nlohmann::json::parse(input);
  } catch (const nlohmann::json::exception &) {
    return nlohmann::json();
  }
}

std::string string_member(const nlohmann::json &object, const char *key) {
  if (!object.is_object() || !object.contains(key)) return {};
  const auto &value = object.at(key);
  return value.is_string() ? value.get<std::string>() : std::string();
}

}  // namespace

ChatParserSelection select_chat_parsers(std::string_view reasoning_flag,
                                        std::string_view tool_call_flag,
                                        const std::function<AutoParserInputs()> &detection_inputs) {
  ChatParserSelection selection;
  struct Field {
    std::string_view flag_value;
    std::string_view flag;
    std::string_view label;
    std::string *effective;
    ChatParserProvenance *provenance;
  };
  Field fields[] = {
      {reasoning_flag, "--reasoning-parser", "reasoning parser", &selection.reasoning_parser,
       &selection.reasoning_provenance},
      {tool_call_flag, "--tool-call-parser", "tool-call parser", &selection.tool_call_parser,
       &selection.tool_call_provenance},
  };
  bool detect = false;
  for (Field &field : fields) {
    if (field.flag_value.empty()) {
      field.provenance->selected_by = "default auto";
      selection.log.push_back(std::string(field.flag) + " not given: detecting it as with auto");
      detect = true;
    } else if (field.flag_value == kAutoChatParser) {
      field.provenance->selected_by = "auto";
      detect = true;
    } else if (field.flag_value == kNoChatParser) {
      field.provenance->selected_by = "none";
    } else {
      field.provenance->selected_by = "flag";
      *field.effective = std::string(field.flag_value);
    }
  }
  if (!detect) return selection;

  AutoParserInputs inputs = detection_inputs();
  inputs.reasoning_parser_auto = fields[0].provenance->selected_by.ends_with("auto");
  inputs.tool_call_parser_auto = fields[1].provenance->selected_by.ends_with("auto");
  AutoParserResolution resolved = resolve_auto_parsers(inputs);
  selection.log.insert(selection.log.end(), resolved.log.begin(), resolved.log.end());
  const std::optional<std::string> detected[] = {resolved.reasoning_parser, resolved.tool_call_parser};
  const std::string sources[] = {resolved.reasoning_parser_source, resolved.tool_call_parser_source};
  for (std::size_t i = 0; i < 2; ++i) {
    Field &field = fields[i];
    if (!field.provenance->selected_by.ends_with("auto")) continue;
    const std::string name = detected[i].value_or("");
    if (name.empty()) continue;
    field.provenance->detected_from = sources[i];
    const bool implemented = i == 0 ? make_reasoning_detector(name, false).has_value()
                                    : find_tool_call_detector(name) != nullptr;
    if (implemented) {
      *field.effective = name;
      continue;
    }
    const std::string native = joined(i == 0 ? reasoning_parser_names() : tool_call_parser_names());
    if (field.provenance->selected_by == "auto")
      throw std::invalid_argument(std::string(field.flag) + " auto detected '" + name + "' from " +
                                  sources[i] + ", which QVAC Grid does not implement (native parsers: " +
                                  native + "); name one of them or none");
    field.provenance->unimplemented = name;
    selection.log.push_back("WARNING: " + std::string(field.flag) + " not given and detection found '" +
                            name + "' from " + sources[i] +
                            ", which QVAC Grid does not implement (native parsers: " + native +
                            "); serving without a " + std::string(field.label) + ". Pass " +
                            std::string(field.flag) + " with one of them or none to choose.");
  }
  return selection;
}

json::Value chat_parser_selection_json(const ChatParserSelection &selection) {
  const auto nullable = [](const std::string &text) {
    return text.empty() ? json::Value() : json::Value(text);
  };
  const auto entry = [&](const std::string &value, const ChatParserProvenance &provenance) {
    return json::Value(json::Value::Object{
        {"value", nullable(value)},
        {"selected_by", json::Value(provenance.selected_by)},
        {"detected_from", nullable(provenance.detected_from)},
        {"unimplemented", nullable(provenance.unimplemented)}});
  };
  return json::Value(json::Value::Object{
      {"reasoning_parser", entry(selection.reasoning_parser, selection.reasoning_provenance)},
      {"tool_call_parser", entry(selection.tool_call_parser, selection.tool_call_provenance)}});
}

AutoParserInputs chat_parser_detection_inputs(const std::filesystem::path &model_directory,
                                              const ServingModelAdapter &adapter,
                                              bool explicit_chat_template) {
  AutoParserInputs inputs;
  inputs.explicit_chat_template = explicit_chat_template;
  inputs.chat_template = adapter.chat_template_source();
  const auto config = read_json(model_directory / "config.json");
  if (config.is_object() && config.contains("architectures") &&
      config.at("architectures").is_array() && !config.at("architectures").empty() &&
      config.at("architectures").front().is_string())
    inputs.architecture = config.at("architectures").front().get<std::string>();
  inputs.model_type = string_member(config, "model_type");
  // The tokenizer's response_template (tokenizer_config.json), when it is an
  // object; its field names decide the fallback.
  const auto tokenizer_config = read_json(model_directory / "tokenizer_config.json");
  if (tokenizer_config.is_object() && tokenizer_config.contains("response_template") &&
      tokenizer_config.at("response_template").is_object()) {
    std::vector<std::string> names;
    const auto &response_template = tokenizer_config.at("response_template");
    if (response_template.contains("fields") && response_template.at("fields").is_object())
      for (auto it = response_template.at("fields").begin();
           it != response_template.at("fields").end(); ++it)
        names.push_back(it.key());
    inputs.response_template_fields = std::move(names);
  }
  inputs.vocabulary = [model_directory] {
    const Tokenizer tokenizer(model_directory);
    return tokenizer.encoded_vocabulary();
  };
  return inputs;
}

}  // namespace qvac_grid
