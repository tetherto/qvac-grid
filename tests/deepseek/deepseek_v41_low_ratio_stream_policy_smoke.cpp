// DeepSeek V4.1 low-ratio attention side-stream envelope: without a package
// low_ratio_stream_policy every layer stays serial; a policy enables captured
// decode and target-verify forwards up to its row limits and never eager,
// extend or late-tail forwards; malformed policies are refused.
#include "qvac_grid/utils/json.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"

#include <iostream>
#include <stdexcept>

using namespace qvac_grid;

int main() {
  try {
    DSV4LowRatioMetadata decode, verify, extend, tail;
    decode.decode = true;
    verify.speculative = true;
    tail.decode = true;
    tail.late_tail = true;
    const DeepseekV41LowRatioStreamPolicy defaults;
    for (const auto *m : {&decode, &verify, &extend, &tail})
      for (const std::int64_t rows : {1, 64, 512})
        if (defaults.allows(*m, rows, true))
          throw std::runtime_error("a package without a policy must stay serial");
    const auto policy = deepseek_v41_parse_low_ratio_stream_policy(json::parse(
        R"({"format_version": 1, "decode_max_rows": 64, "target_verify_max_rows": 512})"));
    if (!policy.allows(decode, 1, true) || !policy.allows(decode, 64, true) ||
        policy.allows(decode, 65, true) || policy.allows(decode, 0, true) ||
        policy.allows(decode, 8, false))
      throw std::runtime_error("decode overlap must cover captured rows 1..64 only");
    if (!policy.allows(verify, 384, true) || !policy.allows(verify, 512, true) ||
        policy.allows(verify, 513, true) || policy.allows(verify, 8, false))
      throw std::runtime_error("verify overlap must cover captured rows 1..512 only");
    if (policy.allows(extend, 8, true) || policy.allows(tail, 8, true))
      throw std::runtime_error("extend and late-tail forwards must stay serial");
    const auto verify_only = deepseek_v41_parse_low_ratio_stream_policy(json::parse(
        R"({"format_version": 1, "decode_max_rows": 0, "target_verify_max_rows": 64})"));
    if (verify_only.allows(decode, 1, true) || !verify_only.allows(verify, 64, true))
      throw std::runtime_error("a zero decode limit must keep decode serial");
    int refused = 0;
    for (const char *invalid :
         {R"({"format_version": 2, "decode_max_rows": 64, "target_verify_max_rows": 512})",
          R"({"format_version": 1, "decode_max_rows": -1, "target_verify_max_rows": 512})",
          R"({"format_version": 1, "target_verify_max_rows": 512})"}) {
      try {
        (void)deepseek_v41_parse_low_ratio_stream_policy(json::parse(invalid));
      } catch (const std::exception &) {
        ++refused;
      }
    }
    if (refused != 3)
      throw std::runtime_error("invalid low-ratio stream policy was accepted");
    std::cout << "PASS V4.1 low-ratio stream envelope: serial default, captured "
                 "decode/verify limits, three refusals\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
