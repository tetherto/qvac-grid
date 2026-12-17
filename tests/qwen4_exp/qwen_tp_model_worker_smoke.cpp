// Qwen4Exp's TpModelWorker and decode graph configuration: the parts of the
// rank that are Qwen4Exp's own (the shared loop is in
// tests/runtime/scheduler_loop_smoke.cpp).

#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/models/qwen4_exp/qwen_decode_cuda_graph.h"
#include "qvac_grid/models/qwen4_exp/qwen_tp_model_worker.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

void test_decode_graph_batch_buckets() {
  // The rank passes the resolved cuda_graph_config[decode].bs; capture
  // clamps it to the request pool (get_batch_sizes_to_capture).
  const auto resolved = qvac_grid::format_cuda_graph_batch_sizes(
      qvac_grid::generate_decode_cuda_graph_batch_sizes(256, false));
  const qvac_grid::QwenDecodeGraphConfig defaults =
      qvac_grid::make_qwen_decode_graph_config(10, resolved);
  expect(defaults.batch_sizes == std::vector<std::int64_t>({1, 2, 4, 8, 10}),
         "default decode graph buckets do not cover the request pool");
  expect(qvac_grid::make_qwen_decode_graph_config(16, resolved).batch_sizes ==
             std::vector<std::int64_t>({1, 2, 4, 8, 12, 16}),
         "default decode graph buckets diverge from pinned upstream");
  const qvac_grid::QwenDecodeGraphConfig configured =
      qvac_grid::make_qwen_decode_graph_config(16, "1, 3, 10, 16");
  expect(configured.batch_sizes == std::vector<std::int64_t>({1, 3, 10, 16}),
         "configured decode graph buckets changed");
  expect(qvac_grid::make_qwen_decode_graph_config(16, "4,8").batch_sizes ==
             std::vector<std::int64_t>({4, 8}),
         "an explicit list without size 1 was rejected or changed");
  expect(qvac_grid::make_qwen_decode_graph_config(16).batch_sizes.empty(),
         "an unresolved list produced graph buckets");

  expect(defaults.speculative_verify_width == 1,
         "ordinary graph configuration acquired speculative rows");
  for (std::int64_t width : {2, 3, 4}) {
    const auto spec = qvac_grid::make_qwen_decode_graph_config(16, "1,4,8", width);
    expect(spec.speculative_verify_width == width &&
               spec.batch_sizes == std::vector<std::int64_t>({1, 4, 8}),
           "verify width did not propagate independently of batch buckets");
  }
  bool bad_width = false;
  try { (void)qvac_grid::make_qwen_decode_graph_config(16, "", 0); }
  catch (const std::invalid_argument &) { bad_width = true; }
  expect(bad_width, "zero verify width was accepted");
  // No per-model ceiling: the request pool bounds the captured sizes.
  expect(qvac_grid::make_qwen_decode_graph_config(512, qvac_grid::format_cuda_graph_batch_sizes(
             qvac_grid::generate_decode_cuda_graph_batch_sizes(512, false)))
                 .batch_sizes.back() == 512,
         "a native ceiling replaced the resolved decode max_bs");
  expect(qvac_grid::make_qwen_decode_graph_config(200, "1,256,300").batch_sizes ==
             std::vector<std::int64_t>({1, 200}),
         "buckets above the request pool were not clamped");
}

void test_nonpositive_tp_rejected_before_gpu_startup() {
  const char *old_world = std::getenv("QVAC_GRID_TP_WORLD_SIZE");
  const std::string saved_world = old_world ? old_world : "";
  setenv("QVAC_GRID_TP_WORLD_SIZE", "0", 1);
  bool rejected = false;
  try {
    qvac_grid::QwenTpModelWorker worker("/definitely/not/a/model", {}, 0, 128,
                                        1, 2, 256, 0, 0.8, 0.9, true,
                                        nullptr, 1, 0,
                                        qvac_grid::SamplingBackend::kFlashInfer,
                                        true);
  } catch (const std::invalid_argument &error) {
    rejected = std::string(error.what()).find("Qwen4Exp requires a positive --tp-size (got 0)") != std::string::npos;
  }
  if (old_world) {
    setenv("QVAC_GRID_TP_WORLD_SIZE", saved_world.c_str(), 1);
  } else {
    unsetenv("QVAC_GRID_TP_WORLD_SIZE");
  }
  expect(rejected, "a non-positive TP world was not rejected before GPU startup");
}

} // namespace

int main() {
  try {
    test_decode_graph_batch_buckets();
    test_nonpositive_tp_rejected_before_gpu_startup();
  } catch (const std::exception &error) {
    std::cerr << "qwen_tp_model_worker_smoke failure: " << error.what() << '\n';
    return 1;
  }
  std::cout << "qwen_tp_model_worker=ok\n"
            << "decode_graph_batch_buckets=true\n"
            << "nonpositive_tp_rejected=true\n";
  return 0;
}
