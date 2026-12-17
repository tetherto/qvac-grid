#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "launch_test_ranks.h"
#include <ATen/ATen.h>
#include <torch/torch.h>
#include "qvac_grid/mem_cache/paged_sequence_allocator.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_indexer.h"
#include "qvac_grid/models/qwen4_exp/qwen_tp_qsa_attention.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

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
    qvac_grid::QsaAttnBackend backend;
    qvac_grid::ForwardContextScope context(qvac_grid::ForwardContext{backend});
    if (argc != 4) {
      std::cerr << "usage: " << argv[0]
                << " MODEL_DIRECTORY QWEN_KERNEL_MANIFEST QSA_AOT_MODULE\n";
      return 2;
    }
    if (torch::cuda::device_count() < 2) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: TP QSA graph smoke needs two "
                   "CUDA devices\n";
      return 0;
    }
    if (::setenv("QVAC_GRID_KERNEL_MANIFEST", argv[2], 1) != 0)
      throw std::runtime_error("failed to export QWEN_KERNEL_MANIFEST");
    if (!std::getenv("QVAC_GRID_TP_WORLD_SIZE")) return launch_test_ranks(argv);
    const int rank_device = std::stoi(std::getenv("QVAC_GRID_TP_RANK"));
    at::manual_seed(20261018);
    const std::vector<int> devices = {rank_device};
    auto group = std::make_shared<qvac_grid::NcclGroup>(devices);
    for (const int device : devices)
      (void)qvac_grid::qwen_package_kernels(device, argv[2]);

    constexpr std::int64_t prefix_tokens = 67;
    constexpr std::int64_t capacity = 2052;
    constexpr std::int64_t state_slots = 17;
    constexpr std::int64_t graph_state = 16;
    constexpr std::int64_t eager_state = 15;
    constexpr std::int64_t page_size = 64;
    constexpr std::int64_t page_count = 129;
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    std::vector<std::shared_ptr<qvac_grid::PagedAttentionKvPool>> pools;
    std::vector<std::unique_ptr<qvac_grid::PagedSequenceAllocator>> allocators;
    pools.reserve(devices.size());
    for (const int device : devices) {
      auto pool = std::make_shared<qvac_grid::PagedAttentionKvPool>(
          state_slots, capacity, page_size, page_count, 256,
          at::Device(at::kCUDA, device), at::kBFloat16);
      allocators.push_back(std::make_unique<qvac_grid::PagedSequenceAllocator>(*pool));
      pools.push_back(std::move(pool));
    }
    qvac_grid::QwenTensorParallelQsaAttention attention(
        checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), "model.language_model.layers.3.self_attn.", argv[3],
        devices, state_slots, capacity, group,
        /*capture_collective_reference=*/false, /*flash_attention_ops=*/{},
        pools);
    for (const auto &allocator : allocators) {
      auto& pool_allocator = *allocator;
      const auto graph_allocation = pool_allocator.allocate_sequence(graph_state);
      const auto eager_allocation = pool_allocator.allocate_sequence(eager_state);
      if (!graph_allocation || !eager_allocation ||
          !pool_allocator.reserve(*graph_allocation, prefix_tokens + 1) ||
          !pool_allocator.reserve(*eager_allocation, prefix_tokens + 1)) {
        throw std::runtime_error("TP QSA graph test allocation failed");
      }
    }

    const auto bf16_0 = at::TensorOptions()
                            .device(at::Device(at::kCUDA, rank_device))
                            .dtype(at::kBFloat16);
    const auto i64_0 =
        at::TensorOptions().device(at::Device(at::kCUDA, rank_device)).dtype(at::kLong);
    const at::Tensor prefix = at::randn({prefix_tokens, 2560}, bf16_0);
    const at::Tensor prefix_positions =
        at::arange(prefix_tokens, i64_0).repeat({3, 1});
    attention.seed_prefix(prefix, prefix_positions, graph_state);
    attention.seed_prefix(prefix, prefix_positions, eager_state);

    std::vector<at::Tensor> graph_inputs;
    std::vector<at::Tensor> graph_positions;
    std::vector<at::Tensor> graph_states;
    std::vector<std::unique_ptr<qvac_grid::QwenQsaGraphMetadataBuilder>>
        builders;
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
      const at::Device device(at::kCUDA, devices[rank]);
      graph_inputs.push_back(
          at::randn({1, 2560},
                    at::TensorOptions().device(device).dtype(at::kFloat))
              .to(at::kBFloat16));
      graph_positions.push_back(at::zeros(
          {3, 1}, at::TensorOptions().device(device).dtype(at::kLong)));
      graph_states.push_back(
          at::zeros({1}, at::TensorOptions().device(device).dtype(at::kInt)));
      builders.push_back(
          std::make_unique<qvac_grid::QwenQsaGraphMetadataBuilder>(pools[rank],
                                                                   device));
    }

    std::vector<at::Tensor> graph_outputs;
    std::vector<qvac_grid::QwenQsaDecodeGraphMetadata> captured_metadata;
    qvac_grid::MultiDeviceCudaGraph graph(devices);
    {
      const qvac_grid::ModelCaptureMode capture_mode;
      graph.capture(
          [&] {
            std::vector<qvac_grid::QwenQsaDecodeGraphMetadata> metadata;
            metadata.reserve(devices.size());
            for (std::size_t rank = 0; rank < devices.size(); ++rank) {
              metadata.push_back(builders[rank]->decode(graph_positions[rank],
                                                        graph_states[rank]));
            }
            graph_outputs = attention
                                .forward_ranks(graph_inputs, graph_positions,
                                               graph_states, &metadata)
                                .outputs;
            captured_metadata = std::move(metadata);
            return graph_outputs.front();
          },
          /*warm_up=*/true);
    }

    std::vector<at::Tensor> active_inputs;
    std::vector<at::Tensor> eager_positions;
    std::vector<at::Tensor> eager_states;
    graph.activate_streams();
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
      active_inputs.push_back(
          at::randn({1, 2560}, graph_inputs[rank].options().dtype(at::kFloat))
              .to(at::kBFloat16));
      graph_inputs[rank].copy_(active_inputs[rank]);
      graph_positions[rank].fill_(prefix_tokens);
      graph_states[rank].fill_(graph_state);
      eager_positions.push_back(
          at::full({3, 1}, prefix_tokens, graph_positions[rank].options()));
      eager_states.push_back(
          at::full({1}, eager_state, graph_states[rank].options()));
    }
    graph.replay();
    graph.synchronize();
    std::vector<at::Tensor> replay_outputs;
    for (const at::Tensor &output : graph_outputs)
      replay_outputs.push_back(output.clone());
    const std::vector<at::Tensor> graph_selections =
        attention.last_selected_tokens();
    std::vector<at::Tensor> replay_selections;
    for (const at::Tensor &selection : graph_selections)
      replay_selections.push_back(selection.clone());
    graph.synchronize();

    const auto eager =
        attention.forward_ranks(active_inputs, eager_positions, eager_states);
    double max_error = 0.0;
    bool selections_exact = true;
    const std::vector<at::Tensor> eager_selections =
        attention.last_selected_tokens();
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
      max_error = std::max(max_error, (replay_outputs[rank].to(at::kFloat) -
                                       eager.outputs[rank].to(at::kFloat))
                                          .abs()
                                          .max()
                                          .item<double>());
      selections_exact = selections_exact && at::equal(replay_selections[rank],
                                                       eager_selections[rank]);
    }
    const bool finite =
        std::all_of(replay_outputs.begin(), replay_outputs.end(),
                    [](const at::Tensor &output) {
                      return at::isfinite(output).all().item<bool>();
                    });
    const bool exact = max_error == 0.0 && selections_exact;
    const bool no_python = !python_runtime_mapped();
    std::cout << "component=qwen_tp_qsa_graph\n"
              << "devices=2\n"
              << "graph_vs_eager_max_abs_error=" << max_error << "\n"
              << "selection_exact=" << (selections_exact ? "true" : "false")
              << "\n"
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
