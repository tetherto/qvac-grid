#include "qvac_grid/parser/reasoning_parser.h"
#include "qvac_grid/function_call/function_call_parser.h"
#include <iostream>

int main() {
  using namespace qvac_grid;
  const auto require = [](bool ok, const char* why) { if (!ok) throw std::logic_error(why); };
  try {
    const std::string text = "<think>reason</think>answer";
    for (const auto& name : reasoning_parser_names()) {
      for (std::size_t width = 1; width <= text.size(); ++width) {
        auto parser = make_reasoning_detector(name, false);
        std::string normal, reasoning;
        for (std::size_t at = 0; at < text.size(); at += width) {
          const auto part = parser->parse_streaming_increment(std::string_view(text).substr(at, width));
          normal += part.normal_text; reasoning += part.reasoning_text;
        }
        const auto tail = parser->finish();
        normal += tail.normal_text; reasoning += tail.reasoning_text;
        require(normal == "answer" && reasoning == "reason", "reasoning marker split changed output");
      }
    }
    for (const auto& name : tool_call_parser_names()) {
      const auto* detector = find_tool_call_detector(name);
      for (int repeat = 0; repeat < 2; ++repeat) {
        auto parser = detector->make_stream_parser({});
        std::string content;
        for (const char c : std::string("plain text"))
          content += parser->parse_streaming_increment(std::string_view(&c, 1)).content;
        content += parser->finish().content;
        require(content == "plain text" && !parser->has_tool_calls(), "plain tool stream/reset changed");
      }
    }
    std::cout << "registered reasoning detectors at all chunk widths and tool parser reset pass\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
