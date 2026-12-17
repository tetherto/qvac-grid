#pragma once

// The effective --reasoning-parser and --tool-call-parser, resolved once at
// startup before the weights load:
// - `auto` (also what an omitted flag means): detection
//   (parser/template_detection.h): the chat template's rules, else the
//   architecture table, else the tokenizer's response_template; nothing
//   detected disables that parser;
// - `none` (QVAC Grid extension): no parser, raw output;
// - any other value: that parser.
// A detected name QVAC Grid does not implement is refused for an explicit
// `auto`; for an omitted flag it is logged as a warning and that parser is
// served off.

#include "qvac_grid/parser/template_detection.h"
#include "qvac_grid/utils/json.h"

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

class ServingModelAdapter;

inline constexpr std::string_view kAutoChatParser = "auto";
inline constexpr std::string_view kNoChatParser = "none";

// How one parser was chosen.
struct ChatParserProvenance {
  // "flag" (named on the command line), "none", "auto", or "default auto"
  // (the flag was omitted).
  std::string selected_by;
  // auto and default auto: where detection found the parser; empty when it
  // found none.
  std::string detected_from;
  // default auto only: the detected parser QVAC Grid does not implement,
  // served off.
  std::string unimplemented;
};

struct ChatParserSelection {
  // Empty serves raw output.
  std::string reasoning_parser;
  std::string tool_call_parser;
  ChatParserProvenance reasoning_provenance;
  ChatParserProvenance tool_call_provenance;
  // Startup log lines, in order.
  std::vector<std::string> log;
};

// `reasoning_flag` / `tool_call_flag` are the flag values as given (empty
// when omitted). `detection_inputs` is called only when a flag is `auto` or
// omitted. Throws std::invalid_argument for a parser an explicit `auto`
// detects that no parser is registered under; explicit names are checked by
// validate_chat_parsers.
[[nodiscard]] ChatParserSelection select_chat_parsers(
    std::string_view reasoning_flag, std::string_view tool_call_flag,
    const std::function<AutoParserInputs()> &detection_inputs);

// The selection as /server_info's chat_parsers: per parser its value,
// selected_by, detected_from and unimplemented (null when not applicable).
[[nodiscard]] json::Value chat_parser_selection_json(const ChatParserSelection &selection);

// The detection inputs of a checkpoint: config.json's architecture and
// model_type, the adapter's chat template, the tokenizer vocabulary (loaded
// on demand) and tokenizer_config.json's response_template fields.
[[nodiscard]] AutoParserInputs chat_parser_detection_inputs(
    const std::filesystem::path &model_directory, const ServingModelAdapter &adapter,
    bool explicit_chat_template);

}  // namespace qvac_grid
