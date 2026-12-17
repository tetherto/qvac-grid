// DeepSeek attention side-stream envelope: every mode keeps the SM90 row limit
// (64) unless a package attention_stream_policy raises the TARGET_VERIFY limit;
// malformed or narrowing policies are refused.
#include "qvac_grid/utils/json.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attention.h"

#include <iostream>
#include <stdexcept>

using namespace qvac_grid;

int main() {
  try {
    const DeepseekV4AttentionStreamPolicy defaults;
    for (const auto mode : {ForwardMode::DECODE, ForwardMode::TARGET_VERIFY,
                            ForwardMode::EXTEND, ForwardMode::DRAFT_EXTEND_V2}) {
      if (defaults.allows(mode, 0) || !defaults.allows(mode, 1) ||
          !defaults.allows(mode, 64) || defaults.allows(mode, 65))
        throw std::runtime_error("default attention overlap envelope is not rows 1..64");
    }
    const auto raised = deepseek_v4_parse_attention_stream_policy(
        json::parse(R"({"format_version": 1, "target_verify_max_rows": 512})"));
    if (!raised.allows(ForwardMode::TARGET_VERIFY, 384) ||
        !raised.allows(ForwardMode::TARGET_VERIFY, 512) ||
        raised.allows(ForwardMode::TARGET_VERIFY, 513) ||
        raised.allows(ForwardMode::TARGET_VERIFY, 0) ||
        !raised.allows(ForwardMode::DECODE, 64) ||
        raised.allows(ForwardMode::DECODE, 65) ||
        raised.allows(ForwardMode::EXTEND, 65))
      throw std::runtime_error("package policy must raise only TARGET_VERIFY");
    int refused = 0;
    for (const char *invalid :
         {R"({"format_version": 2, "target_verify_max_rows": 512})",
          R"({"format_version": 1, "target_verify_max_rows": 32})",
          R"({"format_version": 1})"}) {
      try {
        (void)deepseek_v4_parse_attention_stream_policy(json::parse(invalid));
      } catch (const std::exception &) {
        ++refused;
      }
    }
    if (refused != 3)
      throw std::runtime_error("invalid attention stream policy was accepted");
    std::cout << "PASS attention stream envelope: default 64, verify raise, "
                 "three refusals\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
