// The implemented reasoning parsers, under their --reasoning-parser names,
// with the tokens of the detector each name selects. A new format adds one row
// here.

#include "qvac_grid/parser/reasoning_parser.h"

#include <utility>

namespace qvac_grid {
namespace {

struct DetectorEntry {
  std::string_view name;
  std::string_view think_start_token;
  std::string_view think_end_token;
  std::string_view tool_start_token;
  // Reasoning is forced for these names.
  bool forces_reasoning = false;
};

const std::vector<DetectorEntry> &detector_map() {
  // qwen3: <think>...</think>, a <tool_call> also ends reasoning. The
  // DeepSeek V4 entries set no tool_start_token: reasoning ends only at
  // </think>. Chat output with this parser configured is parsed by token id
  // through the DeepSeek V4 encoding adapter instead.
  static const std::vector<DetectorEntry> table{
      {"deepseek-v4", "<think>", "</think>", ""},
      {"deepseek-v41", "<think>", "</think>", ""},
      {"glm45", "<think>", "</think>", "<tool_call>"},
      {"dots", "<think>", "</think>", "<tool_call>"},
      {"qwen3", "<think>", "</think>", "<tool_call>"},
      {"qwen3-thinking", "<think>", "</think>", "<tool_call>", true},
      {"minimax", "<think>", "</think>", "<tool_call>", true},
      {"nanbeige", "<think>", "</think>", "<tool_call>"},
      {"interns1", "<think>", "</think>", "<tool_call>"},
  };
  return table;
}

}  // namespace

std::optional<ReasoningFormatDetector>
make_reasoning_detector(std::string_view name, bool force_reasoning, bool stream_reasoning,
                        std::string previous_content, bool force_nonempty_content) {
  for (const DetectorEntry &entry : detector_map()) {
    if (entry.name != name) continue;
    return ReasoningFormatDetector(std::string(entry.think_start_token),
                                   std::string(entry.think_end_token),
                                   std::string(entry.tool_start_token),
                                   force_reasoning || entry.forces_reasoning, stream_reasoning,
                                   force_nonempty_content, std::move(previous_content));
  }
  return std::nullopt;
}

std::vector<std::string> reasoning_parser_names() {
  std::vector<std::string> names;
  for (const DetectorEntry &entry : detector_map()) names.emplace_back(entry.name);
  return names;
}

}  // namespace qvac_grid
