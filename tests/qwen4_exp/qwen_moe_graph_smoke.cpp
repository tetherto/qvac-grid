#include <ATen/ATen.h>
#include <torch/torch.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <poll.h>
#include <spawn.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/models/qwen4_exp/qwen_moe_sublayer.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "launch_test_ranks.h"

extern char** environ;

namespace {



bool python_runtime_mapped() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    if (line.find("libpython") != std::string::npos)
      return true;
  }
  return false;
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 4 || argc > 6) {
      std::cerr << "usage: " << argv[0]
                << " MODEL_DIRECTORY COMMON_OPS_SO QWEN_KERNEL_MANIFEST [VERIFY_WIDTH=1] [deterministic]\n";
      return 2;
    }
    if (torch::cuda::device_count() < 2) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: Qwen MoE graph smoke needs two "
                   "CUDA devices\n";
      return 0;
    }
    if (::setenv("QVAC_GRID_KERNEL_MANIFEST", argv[3], 1) != 0)
      throw std::runtime_error("failed to export QWEN_KERNEL_MANIFEST");
    if (argc == 6) {
      if (std::string(argv[5]) != "deterministic")
        throw std::invalid_argument("expected deterministic mode");
      // The ordinary persistent hyperconnection mix uses atomics. Check
      // graph identity separately with the deterministic path too.
      qvac_grid::set_deterministic_inference(true);
    }
    if (!std::getenv("QVAC_GRID_TP_WORLD_SIZE")) return launch_test_ranks(argv);
    const int rank = std::stoi(std::getenv("QVAC_GRID_TP_RANK"));
    at::manual_seed(20261018);
    const std::vector<int> devices = {rank};
    for (const int device : devices)
      (void)qvac_grid::qwen_package_kernels(device, argv[3]);

    const auto width = argc >= 5 ? std::stoll(argv[4]) : 1;
    if (width < 1) throw std::invalid_argument("verify width must be positive");
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const auto config = qvac_grid::QwenModelConfig::from_model_directory(argv[1]);
    auto group = std::make_shared<qvac_grid::NcclGroup>(devices);
    // Refuse the retired layout before loading any weights or allocating MoE.
    bool rejected = false;
    try {
      qvac_grid::QwenMoeSublayer invalid(checkpoint, "", config, argv[2], {0, 1},
          group, config.hc_count, config.hidden_size, config.hc_lowrank, config.rms_norm_eps);
    } catch (const std::invalid_argument& error) {
      rejected = std::string(error.what()).find("multi-device EP") != std::string::npos;
    }
    if (!rejected) throw std::runtime_error("multi-device EP was not rejected");
    qvac_grid::QwenMoeSublayer layer(
        checkpoint, "model.language_model.layers.3.",
        config, argv[2], devices,
        group, config.hc_count, config.hidden_size, config.hc_lowrank, config.rms_norm_eps,
        qvac_grid::QwenExpertQuantization::Fp8Block128, width);
    std::vector<at::Tensor> graph_inputs;
    graph_inputs.reserve(devices.size());
    for (const int device : devices) {
      graph_inputs.push_back(
          at::randn({width, config.hc_count * config.hidden_size}, at::TensorOptions()
                                       .device(at::Device(at::kCUDA, device))
                                       .dtype(at::kFloat))
              .to(at::kBFloat16));
    }

    std::vector<at::Tensor> graph_outputs;
    qvac_grid::MultiDeviceCudaGraph graph(devices);
    {
      const qvac_grid::ModelCaptureMode capture_mode;
      graph.capture(
          [&] {
            graph_outputs = layer.forward_ranks(graph_inputs);
            return graph_outputs.front();
          },
          /*warm_up=*/true);
    }

    // Capture a second bucket before replaying the first one.  The model-wide
    // routed-expert stream is shared by every bucket.  If its allocations are
    // not routed by capture id on every TP device, this second capture can
    // recycle graph one's intermediates and silently corrupt its replay.
    std::vector<at::Tensor> churn_inputs;
    churn_inputs.reserve(devices.size());
    for (const int device : devices) {
      churn_inputs.push_back(
          at::randn({width + 1, config.hc_count * config.hidden_size}, at::TensorOptions()
                                       .device(at::Device(at::kCUDA, device))
                                       .dtype(at::kFloat))
              .to(at::kBFloat16));
    }
    std::vector<at::Tensor> churn_outputs;
    qvac_grid::MultiDeviceCudaGraph churn_graph(devices);
    {
      const qvac_grid::ModelCaptureMode capture_mode;
      churn_graph.capture(
          [&] {
            churn_outputs = layer.forward_ranks(churn_inputs);
            return churn_outputs.front();
          },
          /*warm_up=*/true);
    }

    std::vector<at::Tensor> active_inputs;
    active_inputs.reserve(devices.size());
    graph.activate_streams();
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
      active_inputs.push_back(
          at::randn({width, config.hc_count * config.hidden_size},
                    graph_inputs[rank].options().dtype(at::kFloat))
              .to(at::kBFloat16));
      graph_inputs[rank].copy_(active_inputs[rank]);
    }
    graph.replay();
    graph.synchronize();
    std::vector<at::Tensor> replay_outputs;
    replay_outputs.reserve(graph_outputs.size());
    for (const at::Tensor &output : graph_outputs)
      replay_outputs.push_back(output.clone());
    graph.synchronize();

    const std::vector<at::Tensor> eager_outputs =
        layer.forward_ranks(active_inputs);
    double max_error = 0.0;
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
      max_error = std::max(max_error, (replay_outputs[rank].to(at::kFloat) -
                                       eager_outputs[rank].to(at::kFloat))
                                          .abs()
                                          .max()
                                          .item<double>());
    }
    const bool finite =
        std::all_of(replay_outputs.begin(), replay_outputs.end(),
                    [](const at::Tensor &output) {
                      return at::isfinite(output).all().item<bool>();
                    });
    const bool exact = max_error == 0.0;
    const bool no_python = !python_runtime_mapped();
    std::cout << "component=qwen_moe_graph\n"
              << "process_rank=" << rank << "\n"
              << "local_devices=1\n"
              << "verify_width=" << width << "\n"
              << "graph_vs_eager_max_abs_error=" << max_error << "\n"
              << "graph_matches_eager=" << (exact ? "true" : "false") << "\n"
              << "finite=" << (finite ? "true" : "false") << "\n"
              << "python_runtime_mapped=" << (no_python ? "false" : "true")
              << "\n";
    return exact && finite && no_python ? 0 : 3;
  } catch (const c10::Error &error) {
    std::cerr << error.what() << "\n";
    return 4;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 5;
  }
}
