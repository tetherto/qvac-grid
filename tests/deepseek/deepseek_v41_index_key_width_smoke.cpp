// The V4.1 indexer's key width: decode and target verify score the request
// table's capacity (the captured graphs' width), so uncaptured decode of any
// sequence length shares one Triton specialization per batch size; prefill
// scores the batch's longest sequence.
#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_metadata.h"

#include <ATen/ATen.h>

#include <iostream>
#include <stdexcept>
#include <string>

using namespace qvac_grid;

namespace {
void require(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}
DSV4LowRatioMetadata metadata(bool decode, bool speculative, std::int64_t longest) {
  DSV4LowRatioMetadata m;
  m.decode = decode;
  m.speculative = speculative;
  m.request_table = at::zeros({4, 4096}, at::kInt);
  m.max_sequence_length = longest;
  return m;
}
}  // namespace

int main() {
  try {
    for (const std::int64_t longest : {1, 323, 352, 1025, 4096}) {
      for (const std::int64_t ratio : {1, 2}) {
        require(low_ratio_index_key_width(metadata(true, false, longest), ratio) == 4096 / ratio,
                "decode width follows the sequence length");
        require(low_ratio_index_key_width(metadata(false, true, longest), ratio) == 4096 / ratio,
                "target-verify width is not the table capacity");
        require(low_ratio_index_key_width(metadata(false, false, longest), ratio) == longest / ratio,
                "prefill width is not the longest sequence");
      }
    }
    bool rejected = false;
    try {
      DSV4LowRatioMetadata missing;
      missing.decode = true;
      (void)low_ratio_index_key_width(missing, 1);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "a missing request table was not rejected");
    std::cout << "V4.1 index key width: decode/verify = table capacity, prefill = longest sequence\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
