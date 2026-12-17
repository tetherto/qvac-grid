#include <ATen/ATen.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

#include "qvac_grid/models/qwen4_exp/qwen_hyperconnection.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

int main(int argc, char** argv) {
  try {
    if ((argc != 2 && argc != 3) || !torch::cuda::is_available()) {
      std::cerr << "usage: " << argv[0]
                << " MODEL_DIRECTORY [QWEN_KERNEL_MANIFEST]\n";
      return 2;
    }

    constexpr std::int64_t tokens = 3;
    constexpr std::int64_t branches = 4;
    constexpr std::int64_t hidden_size = 2560;
    const at::Device device(at::kCUDA, 0);
    torch::manual_seed(13);

    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    qvac_grid::QwenHyperConnection hyper(
        checkpoint,
        "model.language_model.layers.0.mlp_hyper_connection.",
        device);
    std::unique_ptr<qvac_grid::QwenHyperConnection> cubin_hyper;
    // The Qwen4Exp kernel package compiles the Triton mix at run time: its
    // manifest comes from the command line or the environment.
    std::string manifest_path;
    if (argc == 3) {
      manifest_path = argv[2];
    } else if (const char* exported = std::getenv("QVAC_GRID_KERNEL_MANIFEST");
               exported != nullptr) {
      manifest_path = exported;
    }
    if (!manifest_path.empty()) {
      (void)qvac_grid::qwen_package_kernels(device.index(), manifest_path);
      cubin_hyper = std::make_unique<qvac_grid::QwenHyperConnection>(
          checkpoint,
          "model.language_model.layers.0.mlp_hyper_connection.",
          device,
          true,
          branches,
          hidden_size,
          320,
          1.0e-6,
          true);
    }
    const at::Tensor input = at::randn(
        {tokens, branches * hidden_size},
        at::TensorOptions().device(device).dtype(at::kBFloat16));
    const at::Tensor block = at::randn(
        {tokens, hidden_size}, input.options());

    const qvac_grid::QwenHyperMixOutput mixed = hyper.mix(input);
    const at::Tensor combined = hyper.combine(block, mixed.residuals);

    const bool shapes_ok =
        mixed.mixed.sizes() == at::IntArrayRef({tokens, hidden_size}) &&
        combined.sizes() ==
            at::IntArrayRef({tokens, branches * hidden_size});
    const bool finite = at::isfinite(mixed.mixed).all().item<bool>() &&
        at::isfinite(combined).all().item<bool>();

    const qvac_grid::QwenHyperMixOutput replay_mixed = hyper.mix(input);
    const at::Tensor replay_combined = hyper.combine(block, replay_mixed.residuals);
    const bool deterministic = at::equal(mixed.mixed, replay_mixed.mixed) &&
        at::equal(combined, replay_combined);
    bool cubin_matches = true;
    double cubin_max_abs_error = 0.0;
    double cubin_relative_l2 = 0.0;
    if (cubin_hyper) {
      const qvac_grid::QwenHyperMixOutput cubin_mixed = cubin_hyper->mix(input);
      cubin_matches = at::allclose(
          cubin_mixed.mixed, mixed.mixed, 5.0e-2, 5.0e-2);
      const at::Tensor difference =
          cubin_mixed.mixed.to(at::kFloat) - mixed.mixed.to(at::kFloat);
      cubin_max_abs_error = difference.abs().max().item<double>();
      cubin_relative_l2 =
          difference.square().sum().sqrt().item<double>() /
          std::max(mixed.mixed.to(at::kFloat).square().sum().sqrt().item<double>(),
                   1e-12);
      // Above 16 rows the package runs the Inductor kernels of
      // torch.compile(_mix_compute) (qvac_grid.hyperconnection_mix).
      const at::Tensor wide_input = at::randn(
          {32, branches * hidden_size}, input.options());
      const at::Tensor wide_reference = hyper.mix(wide_input).mixed;
      const at::Tensor wide_mixed = cubin_hyper->mix(wide_input).mixed;
      const at::Tensor wide_replay = cubin_hyper->mix(wide_input).mixed;
      const double wide_max_abs_error =
          (wide_mixed.to(at::kFloat) - wide_reference.to(at::kFloat))
              .abs().max().item<double>();
      cubin_matches = cubin_matches &&
          at::allclose(wide_mixed, wide_reference, 5.0e-2, 5.0e-2) &&
          at::equal(wide_mixed, wide_replay);
      std::cout << "inductor_mix_max_abs_error=" << wide_max_abs_error << "\n";
      std::cout << "cubin_max_abs_error=" << cubin_max_abs_error
                << "\ncubin_relative_l2=" << cubin_relative_l2
                << "\ncubin_finite="
                << (at::isfinite(cubin_mixed.mixed).all().item<bool>() ? "true" : "false")
                << "\nlibtorch_abs_max=" << mixed.mixed.abs().max().item<double>()
                << "\n";
    }

    std::cout << "component=qwen_gated_hyperconnection\n"
              << "mixed_shape=" << mixed.mixed.sizes() << "\n"
              << "combined_shape=" << combined.sizes() << "\n"
              << "finite=" << (finite ? "true" : "false") << "\n"
              << "deterministic=" << (deterministic ? "true" : "false")
              << "\nexisting_cubin_matches_libtorch="
              << (cubin_matches ? "true" : "false")
              << "\n";
    return shapes_ok && finite && deterministic && cubin_matches ? 0 : 4;
  } catch (const c10::Error& error) {
    std::cerr << error.what() << "\n";
    return 5;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 6;
  }
}
