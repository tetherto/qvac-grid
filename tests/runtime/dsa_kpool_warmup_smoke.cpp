#include "qvac_grid/layers/attention/dsa_kpool_plan.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <algorithm>
#include <iostream>
#include <set>
#include <stdexcept>

using namespace qvac_grid;
int main() {
  try {
    std::size_t checked = 0;
    for (const auto kpool : {2, 4, 8, 16, 32, 64}) {
      for (const auto context : {1, 64, 65, 1024, 4097}) {
        for (const auto capacity : {1, 2, 4, 9}) {
          const auto signatures = kpool_ragged_layout_warmup_signatures(capacity, context, 64, kpool);
          const std::set<std::string> warmed(signatures.begin(), signatures.end());
          if (capacity >= 4 && context >= 1024 && warmed.size() != 18)
            throw std::runtime_error("missing finite DSA layout specialization classes");
          for (int rows = 1; rows <= capacity; ++rows) {
            for (int seed = 0; seed < 32; ++seed) {
              std::vector<std::int64_t> lengths, slots;
              std::vector<std::int32_t> queries;
              for (int row = 0; row < rows; ++row) {
                const auto length = 1 + (seed * 67 + row * 131) % context;
                lengths.push_back(length); slots.push_back(row + 1);
                queries.push_back(std::min(length, 1 + (seed * 11 + row * 5) % 33));
              }
              const auto plan = make_kpool_cpu_plan(lengths, queries, slots, kpool, 64);
              const auto n = static_cast<std::int64_t>(plan.pool_req.size());
              const auto nt = static_cast<std::int64_t>(plan.tail_req.size());
              const auto nr = static_cast<std::int64_t>(plan.ragged_q_len.size());
              const auto max_length = *std::max_element(lengths.begin(), lengths.end());
              const auto pages = (max_length + 63) / 64;
              // Reconstruct the real packed upload offsets for varied prefix,
              // query, batch and pooling inputs, rather than fixed key strings.
              auto packed = at::empty({2 * n + 2 * nt + 4 * nr}, at::kInt);
              auto aligned = at::empty({rows * pages}, at::kInt);
              const auto base = 2 * n + 2 * nt;
              TritonLaunchArgs args;
              args.pointer(aligned).pointer(packed.narrow(0, base + 2 * nr, nr))
                  .pointer(packed.narrow(0, base, nr)).pointer(packed.narrow(0, base + 3 * nr, nr))
                  .pointer(packed.narrow(0, base + nr, nr))
                  .pointer(aligned).pointer(aligned).pointer(aligned).pointer(aligned).integer(pages)
                  .constexpr_int(64).constexpr_int(kpool).constexpr_int(128).constexpr_int(128);
              if (!warmed.contains(args.signature_key()))
                throw std::runtime_error("served packed DSA plan would compile after startup: " + args.signature_key());
              ++checked;
            }
          }
        }
      }
    }
    for (const auto context : {0LL, -1LL, 2147483648LL}) {
      bool rejected = false;
      try { (void)kpool_ragged_layout_warmup_signatures(1, context, 64, 4); }
      catch (const std::invalid_argument&) { rejected = true; }
      if (!rejected) throw std::runtime_error("invalid DSA warmup capacity accepted");
    }
    std::cout << "PASS " << checked << " packed plans covered before admission\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
