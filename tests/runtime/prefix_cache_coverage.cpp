#include "qvac_grid/mem_cache/prefix_cache_coverage.h"

#include <iostream>
#include <stdexcept>

using namespace qvac_grid;
int main(int argc, char**) {
  try {
    if (argc == 1) {
      PrefixCacheCoverage coverage;
      std::int64_t length, maximum, tail, owns;
      while (std::cin >> length >> maximum >> tail >> owns) {
        coverage.replay_tail_tokens = tail;
        std::cout << coverage.key_limit(length, maximum,
            owns ? PrefixCacheRecordOwnership::kBorrowedOwnStreamingRecord
                 : PrefixCacheRecordOwnership::kIndependentRequest) << '\n';
      }
      return 0;
    }
    const auto expect = [](bool value) {
      if (!value) throw std::runtime_error("prefix-cache coverage mismatch");
    };
    PrefixCacheCoverage ordinary, bounded{128};
    expect(ordinary.key_limit(258, 257) == 257);
    expect(bounded.key_limit(258, 257) == 130);
    expect(bounded.key_limit(384, 383) == 256); // Subtract tail from input length, not max-prefix.
    expect(bounded.key_limit(398, 397) == 270);
    expect(bounded.key_limit(508, 507) == 380);
    expect(bounded.key_limit(2406, 2405) == 2278);
    expect(bounded.key_limit(258, 257,
        PrefixCacheRecordOwnership::kBorrowedOwnStreamingRecord) == 257);
    expect(bounded.key_limit(258, 64) == 64); // Prompt-logprob cap still wins.
    expect(bounded.key_limit(12, 11) == 0);
    bool invalid = false;
    try { (void)PrefixCacheCoverage{-1}.key_limit(258, 257); }
    catch (const std::invalid_argument&) { invalid = true; }
    expect(invalid);
    std::cout << "prefix coverage: default, bounded replay, branch/logprob, owned-record exemption pass\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
