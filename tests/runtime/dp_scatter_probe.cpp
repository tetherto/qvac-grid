#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <iostream>
#include <numeric>
using namespace qvac_grid;
using V = json::Value;
V run(const V& test) {
  std::vector<std::int64_t> counts, shape;
  for (const auto& n : test.at("counts").array()) counts.push_back(n.integer());
  for (const auto& n : test.at("shape").array()) shape.push_back(n.integer());
  DpAttentionConfig config{ParallelTopology(test.at("tp").integer(), test.at("dp").integer()),
      test.at("rank").integer()};
  const auto total = std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
  std::vector<std::int64_t> global_shape{total}, local_shape{test.at("rows").integer()};
  global_shape.insert(global_shape.end(), shape.begin(), shape.end());
  local_shape.insert(local_shape.end(), shape.begin(), shape.end());
  const auto columns = std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies<>());
  auto global = at::arange(total * columns, at::kLong).reshape(global_shape);
  auto local = at::full(local_shape, -1, at::kLong);
  ForwardBatch batch; batch.global_num_tokens_gpu = at::tensor(counts, at::kLong);
  dp_scatter(local, global, batch, config, nullptr);
  const auto cached = batch.dp_local_start_pos;
  const auto [start, n] = get_dp_local_info(batch, config);
  if (!cached.is_same(start)) throw std::runtime_error("DP local slice was not cached");
  V::Array result;
  const auto flat = local.flatten();
  for (std::int64_t i = 0; i < flat.numel(); ++i) result.emplace_back(flat[i].item<std::int64_t>());
  return V(V::Object{{"start", V(start.item<std::int64_t>())}, {"count", V(n.item<std::int64_t>())},
                     {"output", V(std::move(result))}});
}
int main() {
  try {
    std::string line;
    while (std::getline(std::cin, line)) std::cout << http_json::serialize_json(run(json::parse(line))) << '\n';
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
