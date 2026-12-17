#include "qvac_grid/sampling/torch_sampling.h"
#include <ATen/Parallel.h>

#include <iomanip>
#include <iostream>
#include <vector>

int main() {
  at::set_num_threads(1);
  std::cout << std::setprecision(9);
  char mode;
  while (std::cin >> mode) {
    std::int64_t batch;
    std::cin >> batch;
    if (mode == 'H') {
      std::vector<std::int64_t> ks(batch);
      for (auto& k : ks) std::cin >> k;
      std::cout << qvac_grid::sampling_max_top_k(ks).value_or(-1) << '\n';
      continue;
    }
    std::int64_t vocab, bound;
    bool seeded, filtered, min_p;
    std::cin >> vocab >> bound >> seeded >> filtered >> min_p;
    auto probs = at::empty({batch, vocab}, at::kFloat);
    auto ks = at::empty({batch}, at::kLong);
    auto ps = at::empty({batch}, at::kFloat);
    auto ms = at::empty({batch}, at::kFloat);
    for (std::int64_t i = 0; i < batch * vocab; ++i)
      std::cin >> probs.data_ptr<float>()[i];
    for (std::int64_t i = 0; i < batch; ++i) std::cin >> ks.data_ptr<std::int64_t>()[i];
    for (std::int64_t i = 0; i < batch; ++i) std::cin >> ps.data_ptr<float>()[i];
    for (std::int64_t i = 0; i < batch; ++i) std::cin >> ms.data_ptr<float>()[i];
    if (!std::cin) return 2;
    try {
      const auto [weights, indices] = qvac_grid::torch_sampling_weights(
          probs, ks, ps, ms, min_p, seeded,
          bound < 0 ? std::nullopt : std::optional<std::int64_t>(bound), filtered);
      std::cout << "{\"width\":" << weights.size(1) << ",\"weights\":[";
      for (std::int64_t i = 0; i < weights.numel(); ++i)
        std::cout << (i ? "," : "") << weights.data_ptr<float>()[i];
      std::cout << "],\"indices\":[";
      for (std::int64_t i = 0; i < indices.numel(); ++i)
        std::cout << (i ? "," : "") << indices.data_ptr<std::int64_t>()[i];
      std::cout << "]}\n";
    } catch (const std::invalid_argument&) {
      std::cout << "{\"error\":\"seeded_min_p\"}\n";
    }
  }
}
