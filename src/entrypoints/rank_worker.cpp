#include "qvac_grid/kernels/kernel_bundle.h"
#include "qvac_grid/entrypoints/rank_worker.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include <c10/cuda/CUDAGuard.h>

#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

int rank_worker_main(int argc, char **argv) noexcept {
  std::string architecture;
  std::vector<char *> forwarded;
  forwarded.reserve(static_cast<std::size_t>(argc) + 1);
  if (argc > 0)
    forwarded.push_back(argv[0]);
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument(argv[index]);
    if (argument == "--architecture") {
      if (index + 1 >= argc || !architecture.empty()) {
        std::cerr << "qvac_grid_rank_worker: --architecture takes one value, "
                     "once\n";
        return 2;
      }
      architecture = argv[++index];
      continue;
    }
    forwarded.push_back(argv[index]);
  }
  // The engine names the architecture it resolved from the model registry;
  // the rank worker never assumes one.
  if (architecture.empty()) {
    std::cerr << "qvac_grid_rank_worker: --architecture is required\n";
    return 2;
  }
  forwarded.push_back(nullptr);
  const int forwarded_argc = static_cast<int>(forwarded.size() - 1);
  const std::unique_ptr<ModelAdapter> adapter =
      find_model_adapter({architecture});
  const auto factory = adapter ? adapter->rank_worker_factory() : nullptr;
  if (factory == nullptr) {
    std::cerr << "qvac_grid_rank_worker: no per-rank worker for architecture "
              << architecture << '\n';
    return 2;
  }
  try {
    auto process =
        parse_scheduler_process_arguments(forwarded_argc, forwarded.data());
    if (process.local_ranks != 1)
      throw std::invalid_argument(
          "scheduler processes require one TP rank per process");
    configure_kernel_bundle({process.server_args.kernel_bundle, process.server_args.kernel_bundle_record_dir,
                             process.server_args.kernel_bundle_install_root});
    auto rank_args = process;
    return run_scheduler_process(
        std::move(process),
        [rank_args, factory](
            std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous) mutable
            -> std::unique_ptr<RankExecution> {
          const c10::cuda::CUDAGuard guard(
              static_cast<c10::DeviceIndex>(rank_args.device));
          resolve_rank_scheduler_args(
              rank_args.server_args,
              device_memory_capacity_mib(rank_args.device));
          rank_args.schedule = schedule_arguments(rank_args.server_args);
          auto worker = factory(rank_args, std::move(rendezvous));
          if (!worker)
            throw std::runtime_error("model adapter returned no TpModelWorker");
          (void)enable_serving_expandable_cuda_segments();
          activate_serving_forward_stream(rank_args.device);
          return std::make_unique<SchedulerLoop>(
              std::move(worker), make_scheduler_loop_config(rank_args));
        });
  } catch (const std::exception &error) {
    std::cerr << "qvac_grid_rank_worker: " << error.what() << '\n';
  } catch (...) {
    std::cerr << "qvac_grid_rank_worker: non-standard exception\n";
  }
  return 2;
}

} // namespace qvac_grid

int main(int argc, char **argv) {
  return qvac_grid::rank_worker_main(argc, argv);
}
