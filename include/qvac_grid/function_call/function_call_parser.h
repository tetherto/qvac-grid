#pragma once

// The tool-call detector each --tool-call-parser name selects. Any model can
// use any registered parser.

#include <string>
#include <string_view>
#include <vector>

#include "qvac_grid/function_call/base_format_detector.h"

namespace qvac_grid {

// The detector registered under `name`, or nullptr.
[[nodiscard]] const BaseFormatDetector *find_tool_call_detector(std::string_view name);
// Every registered name, in registration order.
[[nodiscard]] std::vector<std::string> tool_call_parser_names();

}  // namespace qvac_grid
