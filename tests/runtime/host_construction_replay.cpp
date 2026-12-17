#include "qvac_grid/mem_cache/hybrid_pool_assembler.h"
#include "qvac_grid/utils/json.h"
#include <ATen/Parallel.h>
#include <algorithm>
#include <iomanip>
#include <iostream>

using namespace qvac_grid;
using I = std::int64_t;
void numbers(std::span<const I> values) {
  std::cout << '[';
  bool comma = false;
  for (auto v : values) { std::cout << (comma ? "," : "") << v; comma = true; }
  std::cout << ']';
}
int main() {
  at::set_num_threads(1);
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      auto op = json::parse(line);
      if (op.at("kind").string() == "split") {
        std::vector<I> sizes;
        for (const auto& v : op.at("sizes").array()) sizes.push_back(v.integer());
        const auto shares = split_hicache_size(op.at("gb").number(), sizes);
        std::cout << '[' << std::setprecision(17);
        for (std::size_t i = 0; i < shares.size(); ++i) std::cout << (i ? "," : "") << shares[i];
        std::cout << "]\n";
        continue;
      }
      const bool mamba = op.at("kind").string() == "mamba";
      const I layers = op.at("layers").integer(), draft = op.at("drafts").integer();
      const auto& b = op.at("budget").array();
      const HostMemoryBudget budget{b[0].integer(), b[1].integer()};
      HostMemoryBudgetScope scope(budget);
      HostPoolConstruction c;
      c.sizing = {op.at("device").integer(), op.at("ratio").number(), op.at("gb").number(), {}};
      const I synced = op.at("sync").integer();
      std::vector<I> sync_calls, allocations;
      c.sizing.sync_fixed_size = [&](I n) { sync_calls.push_back(n); return synced < 0 ? n : std::min(n, synced); };
      const auto mode = op.at("mode").string();
      c.pages = {mode == "off" ? 0 : 64, mode == "off" ? HugepageMode::Off :
          mode == "prefer" ? HugepageMode::Prefer : HugepageMode::Required};
      c.allocate = [&](at::IntArrayRef shape, at::ScalarType type, auto) {
        auto tensor = at::empty(shape, at::TensorOptions().dtype(type));
        allocations.push_back(tensor.nbytes());
        if (op.at("fail_at").integer() == static_cast<I>(allocations.size()))
          throw std::runtime_error("injected allocation failure");
        return tensor;
      };
      I size = 0, row = 0;
      std::vector<I> mappings;
      bool failed = false;
      try {
        if (mamba) {
          auto info = [&](I count, I side_width) {
            MambaStateBufferInfo result;
            result.temporal = at::empty({count, c.sizing.device_capacity, op.at("empty").boolean() ? 0 : 6}, at::kFloat);
            result.conv = {at::empty({count, c.sizing.device_capacity, 3}, at::kHalf),
                           at::empty({count, c.sizing.device_capacity, 5}, at::kHalf)};
            if (op.at("side").boolean())
              result.extra_checkpoint_buffers = {at::empty({c.sizing.device_capacity, side_width}, at::kLong)};
            return result;
          };
          std::vector<MambaStateBufferInfo> drafts;
          for (I d = 0; d < draft; ++d) drafts.push_back(info(1, d + 2));
          auto pool = build_mamba_host_pool(c, info(layers, 3), op.at("layout").string(), drafts);
          size = pool->logical_size(); row = pool->get_size_per_token(); mappings = pool->get_mapping_lengths();
        } else if (op.at("kind").string() == "index") {
          const I page = op.at("page").integer();
          auto pool = build_index_host_pool(c, op.at("pages").integer(), page,
              {layers + draft, page * 132}, op.at("layout").string(), op.at("dcp").integer());
          size = pool->logical_size(); row = pool->get_size_per_token(); mappings = pool->get_mapping_lengths();
        } else {
          const auto explicit_value = op.at("explicit");
          const auto explicit_size = explicit_value.is_null() ? std::optional<I>{} : explicit_value.integer();
          if (op.at("kind").string() == "mla") {
            auto pool = build_mla_host_pool(c, op.at("page").integer(),
                {layers + draft, 16, at::kHalf}, op.at("layout").string(), explicit_size,
                op.at("dcp").integer());
            size = pool->logical_size(); row = pool->get_size_per_token(); mappings = pool->get_mapping_lengths();
          } else {
            auto pool = build_mha_host_pool(c, op.at("page").integer(),
                {layers + draft, 2, 8, at::kHalf}, op.at("layout").string(), explicit_size);
            size = pool->logical_size(); row = pool->get_size_per_token(); mappings = {size * row};
          }
        }
      } catch (const std::exception&) { failed = true; }
      const auto remaining = *HostMemoryBudgetScope::current();
      std::cout << "{\"failed\":" << (failed ? "true" : "false") << ",\"size\":" << size
                << ",\"row\":" << row << ",\"mappings\":";
      numbers(mappings);
      std::cout << ",\"allocations\":"; numbers(allocations);
      std::cout << ",\"sync\":"; numbers(sync_calls);
      std::cout << ",\"budget\":[" << remaining.plain << ',' << remaining.hugetlb << "]}\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  }
}
