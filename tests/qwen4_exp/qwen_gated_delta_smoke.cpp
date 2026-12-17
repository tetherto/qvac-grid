#include <ATen/ATen.h>
#include <torch/torch.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/models/qwen4_exp/qwen_gated_delta.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_speculative_commit.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace {

bool python_runtime_mapped() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    if (line.find("libpython") != std::string::npos) {
      return true;
    }
  }
  return false;
}

double max_difference(const at::Tensor &left, const at::Tensor &right) {
  return (left.to(at::kFloat) - right.to(at::kFloat))
      .abs()
      .max()
      .item<double>();
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 4 || argc > 7) {
      std::cerr
          << "usage: " << argv[0]
          << " MODEL_DIRECTORY COMMON_OPS_SO QWEN_KERNEL_MANIFEST [TP=8] [VERIFY_WIDTH=4] [BACKEND=triton]\n";
      return 2;
    }
    const std::int64_t tensor_parallel_size =
        argc >= 5 ? std::stoll(argv[4]) : 8;
    const std::int64_t verify_width = argc >= 6 ? std::stoll(argv[5]) : 4;
    qvac_grid::LinearAttnBackendOptions backends;
    if (argc == 7) backends.backend = argv[6];
    backends.prefill = "triton";
    if (verify_width < 2 || verify_width > 4)
      throw std::invalid_argument("fixture verify width must be 2, 3 or 4");
    if (!torch::cuda::is_available()) {
      throw std::runtime_error("CUDA is unavailable through LibTorch");
    }
    at::manual_seed(20260912);
    const at::Device device(at::kCUDA, 0);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const auto config = qvac_grid::QwenModelConfig::from_model_directory(argv[1]).gated_delta_config();
    // The layer launches its Triton kernels through the Qwen4Exp package
    // named by the manifest, which compiles them at run time.
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[3]);
    qvac_grid::ModelWeights weights;
    weights.name_mapper = [](std::string name) {
      return qvac_grid::qwen3_5_parameter_name(std::move(name));
    };
    qvac_grid::QwenGatedDeltaDecode layer(
        checkpoint, config, "model.language_model.layers.0.linear_attn.", argv[2],
        device, 0, tensor_parallel_size, 4, nullptr, false, backends, &weights);
    qvac_grid::qwen3_5_load_weights(weights, [&](auto&& visit) {
      for (const auto& name : checkpoint.tensor_names())
        if (name.starts_with("model.language_model.layers.0.linear_attn."))
          visit(name, [&] { return checkpoint.view(name); });
    });
    const at::Tensor hidden =
        at::randn({2, config.hidden_size},
                  at::TensorOptions().device(device).dtype(at::kFloat))
            .to(at::kBFloat16);
    const at::Tensor indices =
        at::tensor({0, 1}, at::TensorOptions().device(device).dtype(at::kInt));

    layer.reset_state();
    const at::Tensor upstream = layer.forward_decode(hidden, indices, true);
    const at::Tensor upstream_conv = layer.convolution_state().clone();
    const at::Tensor upstream_state = layer.recurrent_state().clone();
    layer.reset_state();
    const at::Tensor reference = layer.forward_decode(hidden, indices, false);
    const at::Tensor reference_conv = layer.convolution_state().clone();
    const at::Tensor reference_state = layer.recurrent_state().clone();
    const double output_error = max_difference(upstream, reference);
    const double state_error = max_difference(upstream_state, reference_state);
    const double conv_error = max_difference(upstream_conv, reference_conv);
    const bool finite = at::isfinite(upstream).all().item<bool>();
    const bool shape_ok = upstream.sizes() == at::IntArrayRef({2, config.hidden_size});
    // The kernel casts recurrent output to BF16. State arithmetic is
    // FP32 but reduction order differs from LibTorch's composed reference.
    const bool matches = output_error <= 0.125 && state_error <= 0.02;

    // Production decode captures the package-kernel path on the padding slot
    // and rebinds the state-index tensor to a live request before replay.
    // Compare two replayed recurrent updates with a separate eager instance.
    double graph_decode_output_error = 0.0;
    double graph_decode_conv_error = 0.0;
    double graph_decode_state_error = 0.0;
    {
      layer.reset_state();
      qvac_grid::QwenGatedDeltaDecode eager_layer(
          checkpoint, config, "model.language_model.layers.0.linear_attn.", argv[2],
          device, 0, tensor_parallel_size, 4, nullptr, false, backends);
      at::Tensor graph_hidden =
          at::randn({1, config.hidden_size},
                    at::TensorOptions().device(device).dtype(at::kFloat))
              .to(at::kBFloat16);
      at::Tensor graph_indices =
          at::zeros({1}, at::TensorOptions().device(device).dtype(at::kInt));
      qvac_grid::MultiDeviceCudaGraph graph({0});
      {
        const qvac_grid::ModelCaptureMode capture_mode;
        graph.capture(
            [&] {
              return layer.forward_decode(graph_hidden, graph_indices, true);
            },
            /*warm_up=*/true);
      }
      const at::Tensor active_indices =
          at::full({1}, 3, at::TensorOptions().device(device).dtype(at::kInt));
      graph_indices.copy_(active_indices);
      for (std::int64_t step = 0; step < 2; ++step) {
        const at::Tensor active_hidden =
            at::randn({1, config.hidden_size},
                      at::TensorOptions().device(device).dtype(at::kFloat))
                .to(at::kBFloat16);
        graph_hidden.copy_(active_hidden);
        graph.replay();
        graph.synchronize();
        const at::Tensor graph_output = graph.output().clone();
        const at::Tensor eager_output =
            eager_layer.forward_decode(active_hidden, active_indices, true);
        graph_decode_output_error =
            std::max(graph_decode_output_error,
                     max_difference(graph_output, eager_output));
        graph_decode_conv_error = std::max(
            graph_decode_conv_error,
            max_difference(layer.convolution_state().select(0, 3),
                           eager_layer.convolution_state().select(0, 3)));
        graph_decode_state_error = std::max(
            graph_decode_state_error,
            max_difference(layer.recurrent_state().select(0, 3),
                           eager_layer.recurrent_state().select(0, 3)));
      }
    }
    const bool graph_decode_matches = graph_decode_output_error == 0.0 &&
                                      graph_decode_conv_error == 0.0 &&
                                      graph_decode_state_error == 0.0;

    // TARGET_VERIFY must cache every exact per-step state that sequential
    // decode calls would produce. Acceptance can select any row, including
    // row 0 when the first draft is rejected.
    const std::int64_t key_heads = config.num_key_heads / tensor_parallel_size;
    const std::int64_t value_heads = config.num_value_heads / tensor_parallel_size;
    const std::int64_t conv_width = 2 * key_heads * config.key_dim + value_heads * config.value_dim;
    auto verify_pool = std::make_shared<qvac_grid::MambaStatePool>(3, device);
    verify_pool->reserve_gdn_layers(1, conv_width, config.conv_kernel - 1, value_heads, config.value_dim, config.key_dim);
    verify_pool->reserve_speculative(/*rows=*/2, /*steps=*/verify_width);
    qvac_grid::QwenGatedDeltaDecode verify_layer(
        checkpoint, config, "model.language_model.layers.0.linear_attn.", argv[2],
        device, 0, tensor_parallel_size, 4, verify_pool, false, backends);
    verify_layer.prepare_graph_prefill(/*tokens=*/verify_width, /*max_requests=*/1);

    auto sequential_pool =
        std::make_shared<qvac_grid::MambaStatePool>(3, device);
    sequential_pool->reserve_gdn_layers(1, conv_width, config.conv_kernel - 1, value_heads, config.value_dim,
                                        config.key_dim);
    qvac_grid::QwenGatedDeltaDecode sequential_layer(
        checkpoint, config, "model.language_model.layers.0.linear_attn.", argv[2],
        device, 0, tensor_parallel_size, 4, sequential_pool, false, backends);
    const at::Tensor verify_hidden =
        at::randn({verify_width, config.hidden_size},
                  at::TensorOptions().device(device).dtype(at::kFloat))
            .to(at::kBFloat16);
    const at::Tensor verify_slot =
        at::tensor({1}, at::TensorOptions().device(device).dtype(at::kInt));
    const at::Tensor verify_output =
        verify_layer.forward_prefill_graph(verify_hidden, verify_slot);
    std::vector<at::Tensor> sequential_outputs;
    std::vector<at::Tensor> sequential_conv_states;
    std::vector<at::Tensor> sequential_recurrent_states;
    sequential_conv_states.reserve(verify_width);
    sequential_recurrent_states.reserve(verify_width);
    for (std::int64_t step = 0; step < verify_width; ++step) {
      sequential_outputs.push_back(sequential_layer.forward_decode(
          verify_hidden.narrow(0, step, 1), verify_slot, true));
      sequential_conv_states.push_back(
          sequential_layer.convolution_state().select(0, 1).clone());
      sequential_recurrent_states.push_back(
          sequential_layer.recurrent_state().select(0, 1).clone());
    }
    const at::Tensor sequential_output = at::cat(sequential_outputs, 0);
    const at::Tensor verify_conv_states =
        verify_pool->gdn_intermediate_convolution_windows(0).select(0, 0);
    const at::Tensor verify_recurrent_states =
        verify_pool->gdn_intermediate_temporal(0).select(0, 0);
    double verify_intermediate_conv_error = 0.0;
    double verify_intermediate_state_error = 0.0;
    for (std::int64_t step = 0; step < verify_width; ++step) {
      verify_intermediate_conv_error =
          std::max(verify_intermediate_conv_error,
                   max_difference(
                       verify_conv_states.select(0, step),
                       sequential_conv_states[static_cast<std::size_t>(step)]));
      verify_intermediate_state_error = std::max(
          verify_intermediate_state_error,
          max_difference(
              verify_recurrent_states.select(0, step),
              sequential_recurrent_states[static_cast<std::size_t>(step)]));
    }
    const at::Tensor commit_step =
        at::full({1}, verify_width - 2, at::TensorOptions().device(device).dtype(at::kInt));
    qvac_grid::commit_speculative_states(*verify_pool, verify_slot,
                                         commit_step);
    const double verify_output_error =
        max_difference(verify_output, sequential_output);
    const double verify_conv_error =
        max_difference(verify_layer.convolution_state().select(0, 1),
                       sequential_conv_states[verify_width - 2]);
    const double verify_state_error =
        max_difference(verify_layer.recurrent_state().select(0, 1),
                       sequential_recurrent_states[verify_width - 2]);
    bool changed_width_rejected = false;
    try { verify_layer.prepare_graph_prefill(verify_width + 1, 1); }
    catch (const std::logic_error &) { changed_width_rejected = true; }
    if (!changed_width_rejected)
      throw std::runtime_error("captured GDN verify width was allowed to change");
    bool changed_capacity_rejected = false;
    try { verify_layer.prepare_graph_prefill(verify_width, 2); }
    catch (const std::logic_error &) { changed_capacity_rejected = true; }
    if (!changed_capacity_rejected)
      throw std::runtime_error("captured GDN request capacity was allowed to grow");
    const bool verify_matches =
        verify_output_error <= 0.125 && verify_intermediate_conv_error == 0.0 &&
        verify_intermediate_state_error <= 0.02 && verify_conv_error == 0.0 &&
        verify_state_error <= 0.02;

    std::cout
        << "component=qwen_gated_delta_decode\n"
        << "verify_width=" << verify_width << "\n"
        << "tensor_parallel_size=" << tensor_parallel_size << "\n"
        << "local_key_heads=" << key_heads << "\n"
        << "local_value_heads=" << value_heads << "\n"
        << "backend=" << backends.backend << "\n"
        << "output_shape=" << upstream.sizes() << "\n"
        << "output_max_abs_error=" << output_error << "\n"
        << "state_max_abs_error=" << state_error << "\n"
        << "conv_state_max_abs_error=" << conv_error << "\n"
        << "upstream_cubin_matches_reference=" << (matches ? "true" : "false")
        << "\n"
        << "decode_graph_output_max_abs_error=" << graph_decode_output_error
        << "\ndecode_graph_conv_state_max_abs_error=" << graph_decode_conv_error
        << "\ndecode_graph_recurrent_state_max_abs_error="
        << graph_decode_state_error << "\ndecode_graph_matches_eager="
        << (graph_decode_matches ? "true" : "false") << "\n"
        << "target_verify_output_max_abs_error=" << verify_output_error
        << "\ntarget_verify_conv_state_max_abs_error=" << verify_conv_error
        << "\ntarget_verify_recurrent_state_max_abs_error="
        << verify_state_error
        << "\ntarget_verify_intermediate_conv_max_abs_error="
        << verify_intermediate_conv_error
        << "\ntarget_verify_intermediate_recurrent_max_abs_error="
        << verify_intermediate_state_error
        << "\ntarget_verify_matches_sequential="
        << (verify_matches ? "true" : "false") << "\n"
        << "finite=" << (finite ? "true" : "false") << "\n"
        << "python_runtime_mapped="
        << (python_runtime_mapped() ? "true" : "false") << "\n";
    return shape_ok && finite && matches && conv_error == 0.0 &&
                   graph_decode_matches && verify_matches &&
                   !python_runtime_mapped()
               ? 0
               : 3;
  } catch (const c10::Error &error) {
    std::cerr << error.what() << "\n";
    return 4;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 5;
  }
}
