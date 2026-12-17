// The tool-call parsers implemented here, under their --tool-call-parser
// names. A new format adds its detector under its model family
// (include/qvac_grid/models/<family>/) and one row here.

#include "qvac_grid/function_call/function_call_parser.h"

#include "qvac_grid/models/deepseek_v4/deepseekv4_detector.h"
#include "qvac_grid/models/glm4_moe/glm4_moe_detector.h"
#include "qvac_grid/models/qwen3_coder/qwen3_coder_detector.h"

#include <utility>

namespace qvac_grid {
namespace {

const std::vector<std::pair<std::string_view, const BaseFormatDetector *>> &tool_call_parser_enum() {
  static const DeepSeekV4Detector deepseekv4;
  static const DeepSeekV4Detector deepseekv41(kDeepseekV41Tags);
  static const Glm4MoeDetector glm45;
  static const Glm47MoeDetector glm47;
  static const Qwen3CoderDetector qwen3_coder;
  static const std::vector<std::pair<std::string_view, const BaseFormatDetector *>> table{
      {"deepseekv4", &deepseekv4},
      {"deepseekv41", &deepseekv41},
      {"glm", &glm45},
      {"glm45", &glm45},
      {"glm47", &glm47},
      {"qwen3_coder", &qwen3_coder},
  };
  return table;
}

}  // namespace

const BaseFormatDetector *find_tool_call_detector(std::string_view name) {
  for (const auto &[registered, detector] : tool_call_parser_enum())
    if (registered == name) return detector;
  return nullptr;
}

std::vector<std::string> tool_call_parser_names() {
  std::vector<std::string> names;
  for (const auto &[registered, detector] : tool_call_parser_enum())
    names.emplace_back(registered);
  return names;
}

}  // namespace qvac_grid
