#include <ATen/ATen.h>
#include <torch/torch.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("expected kernel manifest");
    if (!torch::cuda::is_available()) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA unavailable\n";
      return 0;
    }
    const std::vector<int> devices{0};
    (void)qvac_grid::qwen_package_kernels(0, argv[1]);
    // Filtered activation must leave remote-expert rows untouched, including
    // NaN inputs left by an earlier routing pattern. Active rows match the
    // same activation without filtering exactly.
    for (const int index : devices) {
      const at::Device device(at::kCUDA, index);
      auto &kernels = qvac_grid::qwen_package_kernels(index);
      const auto options = at::TensorOptions().device(device).dtype(at::kBFloat16);
      auto input = at::randn({8, 32}, options);
      auto ids = at::tensor({0, -1, 2, -1, 4, -1, 6, -1},
                            at::TensorOptions().dtype(at::kInt)).to(device);
      auto active = ids.ne(-1).unsqueeze(1).expand({8, 16});
      input.masked_fill_(ids.eq(-1).unsqueeze(1).expand_as(input),
                         std::numeric_limits<float>::quiet_NaN());
      auto expected = at::empty({8, 16}, options);
      auto actual = at::full({8, 16}, -7, options);
      qvac_grid::tvm_ffi_call(
          kernels.tvm_function("activation_bf16_t_true", "run_activation"),
          device, input, expected, std::string("silu"));
      qvac_grid::tvm_ffi_call(
          kernels.tvm_function("activation_bf16_t_true", "run_activation_filtered"),
          device, input, actual, ids, std::int64_t{1}, std::string("silu"));
      if (!at::equal(actual.masked_select(active), expected.masked_select(active)) ||
          !actual.masked_select(active.logical_not()).eq(-7).all().item<bool>())
        throw std::runtime_error("filtered activation touched a masked expert row");
    }

    std::cout << "active_rows=exact masked_rows=untouched\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
