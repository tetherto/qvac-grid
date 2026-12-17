#include "qvac_grid/speculative/spec_info.h"
#include "qvac_grid/speculative/decode_preparation.h"

#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/managers/draft_tp_worker.h"
#include "qvac_grid/speculative/draft_worker_common.h"
#include "qvac_grid/speculative/dflash_worker_v2.h"

#include "qvac_grid/utils/json.h"
#include "qvac_grid/model_executor/spec_aux_hidden_state.h"
#include "qvac_grid/speculative/ngram_generation.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
TpModelWorkerStartup dflash_target_worker_startup(const ServerArgs& args,
    std::int64_t target_num_layers, std::int64_t num_loops) {
  TpModelWorkerStartup startup;
  startup.defer_runtime_initialization = true;
  startup.spec_aux_config = resolve_dflash_aux_hidden_state(true, false, [&] {
    const auto path = args.speculative_draft_model_path / "config.json";
    std::ifstream file(path);
    if (!file) throw std::invalid_argument("cannot open DFLASH draft configuration: " + path.string());
    return parse_dflash_draft_config(json::parse(
        std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>())));
  }, target_num_layers, num_loops, [](const std::string& message) { std::cerr << message << '\n'; });
  return startup;
}

std::unique_ptr<TpModelWorker> create_worker(
    const ServerArgs& args, std::unique_ptr<TpModelWorker> target,
    std::unique_ptr<EagleDraftWorker> draft, DSparkWorkerFactory dspark,
    const DFlashTargetResources* dflash) {
  if (!target) throw std::invalid_argument("create_worker requires a target worker");
  auto algorithm = args.speculative_algorithm;
  std::transform(algorithm.begin(), algorithm.end(), algorithm.begin(),
      [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  if (algorithm.empty() || algorithm == "NONE") {
    if (draft) throw std::invalid_argument("draft worker requires --speculative-algorithm");
    return target;
  }
  if (algorithm == "EAGLE" || algorithm == "NEXTN") {
    if (!draft) throw std::invalid_argument("EAGLE requires a loaded draft worker");
    auto* adapter = draft.get();
    auto worker = std::make_unique<EagleWorker>(std::move(target), std::move(draft));
    adapter->attach(*worker);
    return worker;
  }
  if (algorithm == "DSPARK") {
    if (draft || !dspark)
      throw std::invalid_argument("DSPARK requires a model draft/backend factory");
    auto worker = dspark(std::move(target));
    if (!worker) throw std::logic_error("DSPARK factory returned no worker");
    return worker;
  }
  if (algorithm == "DFLASH") {
    if (draft || dspark || !dflash || !dflash->kernels || !dflash->package)
      throw std::invalid_argument("DFLASH requires a staged target and its kernel package");
    const auto& manifest = dflash->package->manifest();
    DraftModelOptions execution;
    execution.linear = LinearOptions{.device = target->model_runner().device(),
                                     .kernels = dflash->kernels};
    execution.kernel_selection.architecture = manifest.architectures().front();
    execution.kernel_selection.sm_target = manifest.target();
    auto worker = std::make_unique<DFlashWorkerV2>(std::move(target), *dflash->kernels, args,
        *dflash->package, std::move(execution));
    // Each startup phase runs on the target, then on the draft
    // (init_memory_pools, init_attention_backends, init_cuda_graphs).
    auto& target_worker = worker->target_worker();
    target_worker.alloc_memory_pool();
    worker->alloc_memory_pool();
    target_worker.init_attention_backends();
    worker->init_attention_backends();
    const auto buckets = dflash->decode_graph_batch_sizes
        ? dflash->decode_graph_batch_sizes() : std::vector<std::int64_t>{};
    if (buckets.empty()) {
      target_worker.init_cuda_graphs();
    } else {
      const auto init = worker->target_cuda_graph_init(buckets);
      target_worker.init_cuda_graphs(&init);
    }
    DFlashDraftGraphConfig graph;
    graph.capture_decode_cuda_graph = !buckets.empty();
    graph.platform_name = "CUDA";
    graph.target_dp_enabled = target_worker.model_runner().dp_attention_config().has_value();
    // Selector sampling is enabled on every non-NPU platform.
    worker->init_cuda_graphs(graph, buckets, true);
    worker->finish_startup();
    return worker;
  }
  if (algorithm == "NGRAM") {
    if (draft) throw std::invalid_argument("NGRAM has no draft model");
    return std::make_unique<NGRAMWorker>(args, std::move(target));
  }
  throw std::invalid_argument("unsupported --speculative-algorithm: " + algorithm);
}
}  // namespace qvac_grid
