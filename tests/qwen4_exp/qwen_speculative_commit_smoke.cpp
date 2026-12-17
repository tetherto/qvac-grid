#include <ATen/ATen.h>
#include <torch/cuda.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_speculative_commit.h"

namespace {

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

at::Tensor window_values(const at::Tensor &like, std::int64_t layer,
                         std::int64_t row, std::int64_t step) {
  const std::int64_t width = like.size(0);
  const std::int64_t window = like.size(1);
  const at::Tensor dims =
      at::arange(width, like.options().dtype(at::kFloat)).unsqueeze(1);
  const at::Tensor columns =
      at::arange(step, step + window, like.options().dtype(at::kFloat))
          .unsqueeze(0);
  return (layer * 10000 + row * 1000 + dims * 100 + columns)
      .to(like.scalar_type());
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " QWEN_PACKAGE_MANIFEST\n";
    return 2;
  }
  if (!torch::cuda::is_available()) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA is unavailable\n";
    return 0;
  }
  try {
    const at::Device device(at::kCUDA, 0);
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[1]);
    constexpr std::int64_t layers = 2;
    constexpr std::int64_t rows = 3;
    constexpr std::int64_t steps = 4;
    qvac_grid::MambaStatePool pool(/*capacity=*/4, device);
    pool.reserve_gdn_layers(layers, /*conv_width=*/3, /*conv_window=*/4,
                            /*value_heads=*/1, /*value_dimension=*/2,
                            /*key_dimension=*/2, at::kBFloat16, at::kFloat);
    for (std::int64_t layer = 0; layer < layers; ++layer) {
      (void)pool.register_gdn_layer(3, 4, 1, 2, 2, at::kBFloat16,
                                    at::kFloat);
    }
    pool.reserve_ple_layers(/*layers=*/1, /*conv_width=*/5,
                            /*conv_window=*/9, at::kBFloat16);
    const std::size_t ple =
        pool.register_ple_layer(5, 9, /*eos_token_id=*/0, at::kBFloat16);
    pool.reserve_speculative(rows, steps);

    for (std::int64_t layer = 0; layer < layers; ++layer) {
      at::Tensor temporal = pool.gdn_intermediate_temporal(layer);
      temporal.copy_(
          (at::arange(temporal.numel(), temporal.options().dtype(at::kFloat)) +
           layer * 100000)
              .view(temporal.sizes()));
      at::Tensor windows =
          pool.gdn_intermediate_convolution_windows(layer);
      for (std::int64_t row = 0; row < rows; ++row) {
        for (std::int64_t step = 0; step < steps; ++step) {
          at::Tensor destination = windows.select(0, row).select(0, step);
          destination.copy_(window_values(destination, layer, row, step));
        }
      }
    }
    at::Tensor ple_storage = pool.ple_intermediate_convolution(ple);
    const at::Tensor ple_dims =
        at::arange(ple_storage.size(1),
                   ple_storage.options().dtype(at::kFloat))
            .view({1, -1, 1});
    const at::Tensor ple_columns =
        at::arange(ple_storage.size(2),
                   ple_storage.options().dtype(at::kFloat))
            .view({1, 1, -1});
    const at::Tensor ple_rows =
        at::arange(rows, ple_storage.options().dtype(at::kFloat))
            .view({-1, 1, 1});
    ple_storage.copy_((50000 + ple_rows * 1000 + ple_dims * 100 + ple_columns)
                          .to(ple_storage.scalar_type()));

    const at::Tensor slots =
        at::tensor({1, 2, 3}, at::TensorOptions().dtype(at::kInt)).to(device);
    const at::Tensor accepted_steps =
        at::tensor({0, 2, 3}, at::TensorOptions().dtype(at::kInt)).to(device);
    qvac_grid::commit_speculative_states(pool, slots, accepted_steps);
    torch::cuda::synchronize(device.index());

    for (std::int64_t layer = 0; layer < layers; ++layer) {
      const at::Tensor temporal = pool.gdn_intermediate_temporal(layer);
      const at::Tensor windows =
          pool.gdn_intermediate_convolution_windows(layer);
      for (std::int64_t row = 0; row < rows; ++row) {
        const std::int64_t step = accepted_steps[row].item<std::int32_t>();
        require(at::equal(pool.gdn_temporal_state(layer).select(0, row + 1),
                          temporal.select(0, row).select(0, step)),
                "GDN temporal commit selected the wrong verify step");
        require(at::equal(pool.gdn_convolution_state(layer).select(0, row + 1),
                          windows.select(0, row).select(0, step)),
                "GDN convolution commit selected the wrong verify window");
      }
    }
    const at::Tensor ple_windows =
        pool.packed_ple_intermediate_convolution_windows().select(0, ple);
    for (std::int64_t row = 0; row < rows; ++row) {
      const std::int64_t step = accepted_steps[row].item<std::int32_t>();
      require(at::equal(pool.ple_convolution_state(ple).select(0, row + 1),
                        ple_windows.select(0, row).select(0, step)),
              "PLE convolution commit selected the wrong verify window");
    }
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
  std::cout << "component=qwen_speculative_commit\nstatus=pass\n";
  return 0;
}
